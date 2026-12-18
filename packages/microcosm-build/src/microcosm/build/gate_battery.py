"""Country-agnostic gate battery: phased evaluation, unconditional reporting.

microcosm#578's acceptance rule ships a candidate iff it beats the incumbent on
the frozen comparison register **and** the versioned invariant battery passes —
"machine-checked in one batched pass, and recorded in both manifests". This
module is the one executor that makes that sentence true the same way for
every country (microcosm#611): a country declares *which* gates run, *when*,
and with *what* thresholds as pure data in its ``checks.json``
(:class:`~microcosm.build.country_spec.GatesManifest`); the battery evaluates
each phase's gates in one batch, writes the full report **before** any
blocking decision, and leaves the block itself to a separate call so the
report on disk can never be a casualty of the failure it documents.

Three disciplines, held by construction rather than convention:

- **Batched within a phase, fail-closed at the phase boundary.** Every gate in
  a phase evaluates even when an earlier one fails (a raising evaluator
  becomes a failed result, never a masked one), and the build stops at the
  boundary where the failure surfaced — a gate sits where its evidence
  appears without giving up the single batched report.
- **Write-then-block.** :meth:`GateBatteryRun.run_phase` persists the full
  report — later phases as ``unreached`` placeholders — before returning;
  :meth:`GateBatteryRun.enforce` may only run afterwards. A build killed
  mid-run leaves a report saying exactly which phases ran, what failed, and
  what was never reached.
- **Every declared gate has exactly one outcome.** ``passed`` / ``failed`` /
  ``not_applicable`` (a reviewed reason declared in the spec) /
  ``evidence_absent`` (no implementation or missing evidence — a named gap,
  never a silent omission) / ``unreached`` (an earlier phase blocked first,
  or, in a phase assembled from stage-level outcomes, an earlier stage of the
  same phase blocked first; such an entry's reason names the entry that
  blocked). Conflating ``unreached`` with ``not_applicable`` is the failure
  mode the battery exists to prevent, so the report carries
  ``phases_evaluated`` and ``blocked_at_phase`` and the attestation covers
  both.

A build may also evaluate a phase's gates at the stages where its evidence
appears, rather than in one batch at the boundary:
:meth:`GateBatteryRun.evaluate_entries` resolves named entries exactly as the
batch would, once each and with the run's registry, :func:`blocking_outcomes`
says whether they stop the build under its posture, and
:func:`assemble_phase_report` gathers them into the phase's
:class:`GatePhaseReport`, which :meth:`GateBatteryRun.record_phase` persists
through the same write-then-block boundary. That keeps fail-fast, gives each
gate its own stage's evidence, and lets the run's report be assembled at the end
(microcosm#1585 item 11). A build whose stages run as separate processes
carries each earlier process's outcomes into the run that records the phases
(:meth:`GateBatteryRun.carry_outcomes`), which then holds them as it holds the
outcomes its own stages produced.

The gate *comparisons* stay in :mod:`microcosm.build.gates` — pure functions
from evidence to :class:`~microcosm.build.gates.GateResult`, shared across
countries. This module adds the *binding* layer between declared gate names
and those functions: a :class:`GateBinding` extracts a gate's evidence from
the phase's :class:`EvidenceContext` and translates declared parameters into
gate keyword arguments. Countries differ in data, not code.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import os
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from microcosm.build.country_spec import (
    CountrySpec,
    GateSelectionSpec,
    GatesManifest,
    SizeDependence,
)
from microcosm.build.gates import (
    GateResult,
    column_implication_gate,
    input_mass_parity_gate,
    tail_concentration_gate,
    weights_audit_gate,
)
from microcosm.build.trace import compute_composition_fingerprint
from microcosm.frame import Frame

__all__ = [
    "BlockingMode",
    "DEFAULT_REGISTRY",
    "EvaluatorBinding",
    "EvidenceContext",
    "FunctionBinding",
    "GATE_BATTERY_ATTESTATION_SCHEMA_VERSION",
    "GATE_BATTERY_PRODUCER",
    "GATE_BATTERY_SCHEMA_VERSION",
    "GateBatteryBlockedError",
    "GateBatteryRun",
    "GateBinding",
    "GateOutcome",
    "GatePhaseReport",
    "GateStatus",
    "ReducedBuild",
    "assemble_phase_report",
    "blocking_outcomes",
    "evaluate_entries",
    "evaluate_phase",
    "gate_phase_report_from_payload",
    "gate_phase_report_payload",
    "part_manifest",
    "reduced_build_record",
    "run_conditions",
]

#: Continues the ``terminal_gates.json`` numbering: schema 3 is the UK-only
#: report the June release shipped (attestation 5); schema 4 is the shared
#: battery shape with phases and the five-state outcome taxonomy; schema 5
#: names each phase by its ``checks.json`` stage, ``<part>.<step>``
#: (1.1 · 4), with the report's fields unchanged. Attestation
#: schema 7 drops the HMAC-SHA256 signature fields of schema 6: a report is
#: tied to its build by the SHA-256 digests the release manifest and the UK
#: certification record, so building it needs no signing key.
GATE_BATTERY_SCHEMA_VERSION = 5
GATE_BATTERY_ATTESTATION_SCHEMA_VERSION = 7
GATE_BATTERY_PRODUCER = "microcosm.build.gate_battery"


# ---------------------------------------------------------------------------
# Canonical JSON (the terminal_gates.py conventions, shared)
# ---------------------------------------------------------------------------


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _json_safe(value: object) -> object:
    """Coerce a gate detail payload into strict-JSON territory.

    Gate details are written by many hands; the report writer must never
    crash on one of them (write-then-block would die with it). Numpy scalars
    collapse to their Python values, non-finite floats and unknown objects
    are preserved as readable strings rather than dropped.
    """

    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return repr(value)
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = (
            list(value)
            if not isinstance(value, (set, frozenset))
            else sorted(value, key=repr)
        )
        return [_json_safe(child) for child in items]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except (TypeError, ValueError):
            pass
    return repr(value)


def _run_policy_payload(entry: GateSelectionSpec) -> dict[str, object]:
    """An entry's run policy as the manifest's digests carry it.

    Each key is present only when armed: a declared condition, a waivable
    entry, a true ``evidence_absent_blocks`` or a declared size dependence
    must ride the policy hash, while the defaults stay out, so an entry that
    declares none of them (and every manifest written before they existed)
    keeps its serialized form and its digests.
    """

    return {
        **(
            {"applies_when": entry.applies_when.to_payload()}
            if entry.applies_when is not None
            else {}
        ),
        **({"evidence_absent_blocks": True} if entry.evidence_absent_blocks else {}),
        **({"waivable": True} if entry.waivable else {}),
        **(
            {"size_dependent": entry.size_dependent.to_payload()}
            if entry.size_dependent is not None
            else {}
        ),
    }


def _gates_manifest_payload(gates: GatesManifest) -> dict[str, object]:
    """Project the exact evaluated manifest into canonical JSON data."""

    return {
        "country": gates.country,
        "version": gates.version,
        "policy": gates.policy,
        "phases": list(gates.phases),
        "gates": [
            {
                "id": entry.id,
                "gate": entry.gate,
                "phase": entry.phase,
                "criticality": entry.criticality,
                "parameters": _json_safe(entry.parameters),
                "not_applicable": entry.not_applicable,
                **_run_policy_payload(entry),
                "notes": entry.notes,
            }
            for entry in gates.gates
        ],
    }


def _gates_binding_payload(gates: GatesManifest) -> dict[str, object]:
    """The manifest a graph node carries as a parameter:
    :func:`_gates_manifest_payload` without each gate's notes.

    A gate node declares the manifest it will evaluate, and its kernel builds
    the manifest again from the package and compares the two. Nothing reads a
    note from the parameter, and the notes are most of the manifest's
    length, which a graph schema bounds (microcosm#1815). A gate's id, check,
    phase, criticality and parameters stay, so the parameter still states the
    executable contract in full.

    The notes stay bound elsewhere: a report's manifest digest is taken over
    :func:`_gates_manifest_payload`, notes included, and a country keys its
    gate kernels on its packaged resources, the gate declarations among them,
    so an edit to a note still re-keys them.
    """

    payload = _gates_manifest_payload(gates)
    return {
        **payload,
        "gates": [
            {key: value for key, value in gate.items() if key != "notes"}
            for gate in payload["gates"]
        ],
    }


# ---------------------------------------------------------------------------
# Evidence and bindings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceContext:
    """Everything one phase can offer its gates.

    Attributes:
        frame: The phase's carrier, when the phase has one (every stage
            boundary does once a build carries
            :class:`~microcosm.frame.Frame`; preflight phases may run
            frameless).
        artifacts: Named runtime evidence the build tool supplies — objects
            not derivable from the frame, e.g. ``"fit_weight_records"``,
            ``"reference_input_mass_totals"``, a parity snapshot, a coverage
            engine adapter. A gate whose declared artifacts are absent
            reports ``evidence_absent`` with the missing keys named.
        spec: The loaded country spec, when available, so bindings can
            derive surfaces from declared manifests (e.g. the QRF output
            surface from ``fit_weighted_qrf_stage*`` operations) instead of
            hand lists.
    """

    frame: Frame | None = None
    artifacts: Mapping[str, object] = field(default_factory=dict)
    spec: CountrySpec | None = None


class GateBinding(Protocol):
    """Binds an allowlisted gate name to evidence extraction and evaluation.

    The gate *comparison* lives in :mod:`microcosm.build.gates`; the binding
    is the country-agnostic adapter that knows what evidence the comparison
    needs, where in the :class:`EvidenceContext` it lives, and how declared
    spec parameters map onto gate keyword arguments.

    ``parameter_keys`` is the binding's declared parameter vocabulary: the
    complete set of spec ``parameters`` keys it can route into the gate.
    :func:`validate_gate_parameters` refuses any declared key outside it
    before a single gate runs, so a typo'd or speculative parameter cannot
    sit inside ``policy_sha256`` while governing nothing.
    """

    name: str
    parameter_keys: frozenset[str]

    def required_artifacts(self, parameters: Mapping[str, Any]) -> frozenset[str]:
        """Artifact keys the gate needs, checked before evaluation."""
        ...

    def requires_frame(self, parameters: Mapping[str, Any]) -> bool:
        """Whether the gate needs the phase's frame."""
        ...

    def evaluate(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> GateResult:
        """Run the gate over the context; returns its verdict."""
        ...

    def evidence_payload(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> object | None:
        """Canonicalizable payload for the entry's ``evidence_sha256`` line,
        or ``None`` when the evidence is fully spec-declared."""
        ...


@dataclass(frozen=True)
class FunctionBinding:
    """A :class:`GateBinding` over a pure gate function.

    Declared spec ``parameters`` pass through as keyword arguments verbatim
    (an unknown parameter raises inside the evaluator and fails the gate
    closed); ``artifact_arguments`` routes named context artifacts into the
    remaining keyword arguments; ``frame_argument`` routes the phase frame.

    Attributes:
        name: The allowlisted gate name.
        gate: The pure gate function returning a
            :class:`~microcosm.build.gates.GateResult` whose ``name`` matches.
        parameter_keys: The spec parameter keys this binding routes — the
            gate function's declarable keyword surface. Fail-closed empty by
            default: a binding that declares nothing accepts no parameters.
        artifact_arguments: Gate keyword argument -> context artifact key.
        frame_argument: Gate keyword argument receiving the phase frame, or
            ``None`` for frameless gates.
        evidence: Optional hook producing the entry's evidence payload from
            ``(context, parameters)``; ``None`` records no evidence hash.
    """

    name: str
    gate: Callable[..., GateResult]
    parameter_keys: frozenset[str] = frozenset()
    artifact_arguments: Mapping[str, str] = field(default_factory=dict)
    frame_argument: str | None = None
    evidence: Callable[[EvidenceContext, Mapping[str, Any]], object] | None = None

    def required_artifacts(self, parameters: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(self.artifact_arguments.values())

    def requires_frame(self, parameters: Mapping[str, Any]) -> bool:
        return self.frame_argument is not None

    def evaluate(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> GateResult:
        kwargs: dict[str, Any] = dict(parameters)
        for argument, artifact_key in self.artifact_arguments.items():
            kwargs[argument] = context.artifacts[artifact_key]
        if self.frame_argument is not None:
            kwargs[self.frame_argument] = context.frame
        return self.gate(**kwargs)

    def evidence_payload(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> object | None:
        if self.evidence is None:
            return None
        return self.evidence(context, parameters)


@dataclass(frozen=True)
class EvaluatorBinding:
    """A :class:`GateBinding` over a country runtime evaluator.

    Where :class:`FunctionBinding` routes declared parameters into a pure gate
    function's keyword arguments, this binding hands its evaluator the whole
    ``(context, parameters)`` pair, so a country runtime adapts its own
    evidence and builds its own reviewed policy objects. It also re-mints
    names. A gate written before the battery mints its own country-flavoured
    result name, and the executor fails any result whose name differs from
    the declared one, so ``legacy_name`` names the one other name the
    evaluator may return, and that result is re-minted under ``name``. Any
    other name passes through, so the executor's name check still fails it
    closed. Lifted unchanged from the UK's ``UKGateBinding``, which is now an
    alias of this class (microcosm#1585 item 11).

    Attributes:
        name: The declared country-neutral gate name the battery expects
            back.
        evaluator: Runs the country gate over ``(context, parameters)``.
            Declared parameters it does not consume pass through to the
            gate call, so an unknown parameter raises and fails closed —
            the same discipline as :class:`FunctionBinding`.
        parameter_keys: The spec parameter keys the evaluator can route —
            checked against every declared entry before any gate runs
            (``validate_gate_parameters``), so a typo'd parameter is
            refused at arm time instead of surfacing as a mid-battery
            evaluator error. Fail-closed empty by default.
        artifact_keys: Context artifact keys the gate needs; missing keys
            resolve to ``evidence_absent`` before evaluation.
        artifact_selector: Optional parameter-dependent override of
            ``artifact_keys`` for bindings whose evidence artifact follows a
            declared parameter.
        needs_frame: Whether the gate reads the phase frame.
        frame_predicate: Optional parameter-dependent override of
            ``needs_frame`` for bindings that serve more than one declared
            entry (the UK coverage gate runs frameless at preflight).
        legacy_name: The country-flavoured name the evaluator mints, when
            it differs from ``name``; the verdict is re-minted under the
            declared name. Any other unexpected name passes through so the
            executor's name check fails it closed.
        evidence: Optional hook producing the entry's ``evidence_sha256``
            payload; ``None`` records no evidence hash.
    """

    name: str
    evaluator: Callable[[EvidenceContext, Mapping[str, Any]], GateResult]
    parameter_keys: frozenset[str] = frozenset()
    artifact_keys: frozenset[str] = frozenset()
    artifact_selector: Callable[[Mapping[str, Any]], frozenset[str]] | None = None
    needs_frame: bool = True
    frame_predicate: Callable[[Mapping[str, Any]], bool] | None = None
    legacy_name: str | None = None
    evidence: Callable[[EvidenceContext, Mapping[str, Any]], object] | None = None

    def required_artifacts(self, parameters: Mapping[str, Any]) -> frozenset[str]:
        if self.artifact_selector is not None:
            return self.artifact_selector(parameters)
        return self.artifact_keys

    def requires_frame(self, parameters: Mapping[str, Any]) -> bool:
        if self.frame_predicate is not None:
            return self.frame_predicate(parameters)
        return self.needs_frame

    def evaluate(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> GateResult:
        result = self.evaluator(context, parameters)
        if self.legacy_name is not None and result.name == self.legacy_name:
            result = replace(result, name=self.name)
        return result

    def evidence_payload(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> object | None:
        if self.evidence is None:
            return None
        return self.evidence(context, parameters)


def _input_mass_evidence(
    context: EvidenceContext, parameters: Mapping[str, Any]
) -> object:
    return {
        "candidate_totals": _json_safe(
            context.artifacts["candidate_input_mass_totals"]
        ),
        "reference_totals": _json_safe(
            context.artifacts["reference_input_mass_totals"]
        ),
    }


#: Bindings for gates whose evidence already travels as plain data. The
#: registry grows as consumers migrate (microcosm#611 increments 2-3); a
#: declared gate with no binding is a named ``evidence_absent`` gap in the
#: report, never a crash, so an incomplete registry cannot manufacture a
#: pass.
DEFAULT_REGISTRY: Mapping[str, GateBinding] = {
    "column_implication": FunctionBinding(
        name="column_implication",
        gate=column_implication_gate,
        parameter_keys=frozenset({"numeric_column", "boolean_column", "threshold"}),
        artifact_arguments={
            "numeric_values": "column_implication_numeric_values",
            "boolean_values": "column_implication_boolean_values",
        },
    ),
    "weights_audit": FunctionBinding(
        name="weights_audit",
        gate=weights_audit_gate,
        parameter_keys=frozenset({"allowed_unweighted"}),
        artifact_arguments={"fit_records": "fit_weight_records"},
    ),
    "input_mass_parity": FunctionBinding(
        name="input_mass_parity",
        gate=input_mass_parity_gate,
        parameter_keys=frozenset(
            {
                "candidate_name",
                "reference_name",
                "relative_tolerance",
                "minimum_reference_total",
                "reviewed_exclusions",
            }
        ),
        artifact_arguments={
            "candidate_totals": "candidate_input_mass_totals",
            "reference_totals": "reference_input_mass_totals",
        },
        evidence=_input_mass_evidence,
    ),
    "tail_concentration": FunctionBinding(
        name="tail_concentration",
        gate=tail_concentration_gate,
        parameter_keys=frozenset(
            {
                "top_k",
                "max_top_share",
                "min_nonzero_records",
                "reviewed_exclusions",
            }
        ),
        artifact_arguments={
            "column_values": "tail_concentration_values",
            "column_weights": "tail_concentration_weights",
        },
    ),
}


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------


class GateStatus(enum.Enum):
    """Exactly one per declared gate entry, in every report."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"
    EVIDENCE_ABSENT = "evidence_absent"
    #: An earlier phase blocked first, or, in a phase assembled from
    #: stage-level outcomes (:func:`assemble_phase_report`), an earlier stage
    #: of the same phase blocked first; the outcome's reason then names the
    #: entry that blocked.
    UNREACHED = "unreached"


#: Statuses a release-blocking entry may hold on a shippable report.
_SHIPPABLE_STATUSES = frozenset({GateStatus.PASSED, GateStatus.NOT_APPLICABLE})

#: Statuses of an entry whose stage ran. ``not_applicable`` is not among
#: them: a declared excuse holds whether or not its phase was reached.
_REACHED_STATUSES = frozenset(
    {GateStatus.PASSED, GateStatus.FAILED, GateStatus.EVIDENCE_ABSENT}
)


@dataclass(frozen=True)
class GateOutcome:
    """One declared entry's resolved status.

    Attributes:
        entry: The spec entry this outcome resolves.
        status: The resolved :class:`GateStatus`.
        result: The gate's verdict — present iff the gate actually
            evaluated (``passed`` / ``failed``).
        reason: Why the gate did not evaluate — required for
            ``not_applicable`` (the reviewed spec reason) and
            ``evidence_absent`` (the named gap).
        evidence_sha256: Canonical hash of the evidence the gate consumed,
            when its binding supplies a payload.
    """

    entry: GateSelectionSpec
    status: GateStatus
    result: GateResult | None = None
    reason: str | None = None
    evidence_sha256: str | None = None

    def __post_init__(self) -> None:
        evaluated = self.status in (GateStatus.PASSED, GateStatus.FAILED)
        if evaluated:
            if self.result is None:
                raise ValueError(
                    f"gate {self.entry.id!r}: status {self.status.value!r} "
                    "requires a GateResult."
                )
            if self.result.passed is not (self.status is GateStatus.PASSED):
                raise ValueError(
                    f"gate {self.entry.id!r}: status {self.status.value!r} "
                    "contradicts the gate result."
                )
        else:
            if self.result is not None:
                raise ValueError(
                    f"gate {self.entry.id!r}: status {self.status.value!r} "
                    "cannot carry a GateResult."
                )
            if (
                self.status in (GateStatus.NOT_APPLICABLE, GateStatus.EVIDENCE_ABSENT)
                and not self.reason
            ):
                raise ValueError(
                    f"gate {self.entry.id!r}: status {self.status.value!r} "
                    "requires a reason."
                )

    def to_payload(self) -> dict[str, object]:
        """The entry's JSON form in the battery report."""

        return {
            "gate": self.entry.gate,
            "phase": self.entry.phase,
            "criticality": self.entry.criticality,
            "status": self.status.value,
            "failures": (
                [str(line) for line in self.result.failures]
                if self.result is not None
                else []
            ),
            "details": (
                _json_safe(dict(self.result.details)) if self.result is not None else {}
            ),
            "reason": self.reason,
        }


#: Detail keys only the battery's fail-closed paths write on a failed result:
#: the evaluator raised (:func:`_evaluate_gate`), returned something other
#: than a ``GateResult`` or a result under another name, or the gate's
#: evidence could not be attested, whether the gate passed or failed
#: (:func:`_resolve_entry`). A result carrying one is a gate that could not
#: measure, or whose measurement cannot be attested, not a measured failure.
#: The UK release contract, which does not import this shard, mirrors the set
#: as ``microcosm.data.contract._UK_GATE_BATTERY_FAIL_CLOSED_DETAIL_KEYS``.
_FAIL_CLOSED_DETAIL_KEYS = frozenset(
    {"evaluation_error", "evidence_error", "returned_type", "returned_gate"}
)


def _measured_failure(outcome: GateOutcome) -> bool:
    """Whether ``outcome`` is a failure its gate measured: what a waiver may
    excuse. A failure the battery failed closed is not one."""

    return (
        outcome.status is GateStatus.FAILED
        and outcome.result is not None
        and not (_FAIL_CLOSED_DETAIL_KEYS & set(outcome.result.details))
    )


@dataclass(frozen=True)
class ReducedBuild:
    """A run on fewer households than a full build, and by how much.

    A sample build of the national release takes a fraction of the base's
    households, a smoke base caps the households it reads from each source,
    and a local-area build can do both. Such a run is never a release
    candidate. On it, a failure its gate measured on an entry that declares
    ``size_dependent`` is recorded and does not block
    (:func:`blocking_outcomes`).

    Attributes:
        sample_fraction: The share of households the run keeps, above 0 and
            at most 1 (a sample of every household is still a sample build),
            or ``None``.
        household_cap: The household cap the run's tool applies, 1 or more,
            or ``None``. The tool decides what it caps: the US base keeps at
            most this many households from each raw ASEC source, so a base
            pooled from several sources can hold more. At least one of the
            two is set.

    Raises:
        TypeError: A fraction that is not a number, a cap that is not an
            int, or a bool for either.
        ValueError: Neither is set, the fraction is not finite or not in
            (0, 1], or the cap is below 1.
    """

    sample_fraction: float | None = None
    household_cap: int | None = None

    def __post_init__(self) -> None:
        fraction = self.sample_fraction
        cap = self.household_cap
        if fraction is None and cap is None:
            raise ValueError(
                "a reduced build states a sample fraction, a household cap or both."
            )
        if fraction is not None:
            if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
                raise TypeError(
                    "ReducedBuild sample_fraction must be a number, got "
                    f"{type(fraction).__name__}."
                )
            if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
                raise ValueError(
                    "ReducedBuild sample_fraction must be finite, above 0 and "
                    f"at most 1, got {fraction!r}."
                )
            object.__setattr__(self, "sample_fraction", float(fraction))
        if cap is not None:
            if isinstance(cap, bool) or not isinstance(cap, int):
                raise TypeError(
                    "ReducedBuild household_cap must be an int, got "
                    f"{type(cap).__name__}."
                )
            if cap < 1:
                raise ValueError(
                    f"ReducedBuild household_cap must be 1 or more, got {cap!r}."
                )

    def to_payload(self) -> dict[str, object]:
        """The reduction as a report and a saved outcomes file carry it, both
        keys always present."""

        return {
            "sample_fraction": self.sample_fraction,
            "household_cap": self.household_cap,
        }


def _require_reduced_build(reduced_build: object) -> ReducedBuild | None:
    if reduced_build is not None and not isinstance(reduced_build, ReducedBuild):
        raise TypeError(
            "reduced_build must be a ReducedBuild or None, got "
            f"{type(reduced_build).__name__}."
        )
    return reduced_build


def reduced_build_record(
    outcome: GateOutcome, *, reduced_build: ReducedBuild | None
) -> dict[str, str] | None:
    """What a reduced build records for an outcome it lets through, or ``None``.

    The entry's declared size dependence (its class and reason) when the run
    is reduced, the entry declares ``size_dependent`` and its gate measured
    the failure (a failure the battery failed closed is not one). Every such
    failure is let through: the record reads no key of the result's details,
    so a check whose size dependence covers only some of its failures is
    declared as separate entries. It depends only on the outcome and the
    reduction, not on the entry's criticality or on whether the run waives
    it, so a report shows the size dependence of every failure it covers.
    """

    declared = _size_dependence_on(outcome.entry, reduced_build=reduced_build)
    if declared is None or not _measured_failure(outcome):
        return None
    return declared.to_payload()


def _size_dependence_on(
    entry: GateSelectionSpec, *, reduced_build: ReducedBuild | None
) -> SizeDependence | None:
    """``entry``'s declared size dependence on a reduced run, else ``None``."""

    if _require_reduced_build(reduced_build) is None:
        return None
    return entry.size_dependent


def blocking_outcomes(
    outcomes: Iterable[GateOutcome],
    *,
    release_candidate: bool,
    synthetic_smoke: bool = False,
    waived: Collection[str] = (),
    reduced_build: ReducedBuild | None = None,
) -> tuple[GateOutcome, ...]:
    """Outcomes that stop the build, under one run posture.

    The rule a phase boundary applies (:meth:`GatePhaseReport.blocking_outcomes`),
    and the one a stage applies to the outcomes :func:`evaluate_entries` just
    returned, so a build that gates stage by stage stops exactly where the
    batch would have blocked.

    A failed release-blocking gate always blocks. A release-blocking
    gate with absent evidence blocks release candidates only: a dev
    build without, say, an incumbent parity snapshot gets an honest
    non-shippable report instead of a crash, while a release build
    cannot excuse missing evidence — a missing frozen reference is not
    a passing gate. An entry declaring ``evidence_absent_blocks`` opts
    out of that dev-posture leniency: its absence blocks every posture
    (the legacy UK weights-audit strictness, ported during the #654
    schema-3 retirement — "an absent audit is not a passing audit").
    Diagnostic entries never block. A failed entry declaring
    ``population_fact_check`` does not block a synthetic smoke build
    (``synthetic_smoke``): the fixture is not the population its facts
    describe, so the failure is recorded in the report and the build
    continues; every other posture blocks on it as usual.

    ``waived`` names the entries the run waives (``GateBatteryRun``'s
    ``waivers``). A waived entry's failure does not block when its gate
    measured it; a failure the battery failed closed (the evaluator raised,
    misnamed its result, or its evidence could not be attested) still
    blocks, as does absent evidence: a waiver excuses a measured result,
    not a gate that could not measure.

    ``reduced_build`` is the run's reduction (``GateBatteryRun``'s
    ``reduced_build``), or ``None`` for a full-size run. On a reduced run, a
    failure its gate measured on an entry declaring ``size_dependent`` does
    not block (:func:`reduced_build_record`); a failure the battery failed
    closed, absent evidence and every other entry's failure block as on a
    full-size run.
    """

    if isinstance(waived, str):
        raise TypeError("waived must be a collection of entry ids, not one string.")
    waived_ids = frozenset(waived)
    _require_reduced_build(reduced_build)
    blocking = []
    for outcome in outcomes:
        if outcome.entry.criticality != "release_blocking":
            continue
        if outcome.status is GateStatus.FAILED:
            if synthetic_smoke and outcome.entry.population_fact_check:
                continue
            if outcome.entry.id in waived_ids and _measured_failure(outcome):
                continue
            if reduced_build_record(outcome, reduced_build=reduced_build) is not None:
                continue
            blocking.append(outcome)
        elif outcome.status is GateStatus.EVIDENCE_ABSENT and (
            release_candidate or outcome.entry.evidence_absent_blocks
        ):
            blocking.append(outcome)
    return tuple(blocking)


@dataclass(frozen=True)
class GatePhaseReport:
    """One phase's batched outcomes."""

    phase: str
    outcomes: tuple[GateOutcome, ...]

    def blocking_outcomes(
        self,
        *,
        release_candidate: bool,
        synthetic_smoke: bool = False,
        waived: Collection[str] = (),
        reduced_build: ReducedBuild | None = None,
    ) -> tuple[GateOutcome, ...]:
        """Outcomes that stop the build at this phase boundary.

        :func:`blocking_outcomes` over this phase's outcomes; its docstring
        states the rule.
        """

        return blocking_outcomes(
            self.outcomes,
            release_candidate=release_candidate,
            synthetic_smoke=synthetic_smoke,
            waived=waived,
            reduced_build=reduced_build,
        )

    @property
    def failures(self) -> tuple[str, ...]:
        """Every failure line across the phase, entry-prefixed."""

        return tuple(
            f"[{outcome.entry.id}] {line}"
            for outcome in self.outcomes
            if outcome.result is not None
            for line in outcome.result.failures
        )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def gate_phase_report_payload(
    report: GatePhaseReport, *, gates: GatesManifest
) -> dict[str, object]:
    """Portable numerical verdicts, bound to their exact declared policy.

    Release IDs and filesystem paths belong to materialization,
    and therefore do not enter a cached evaluation artifact.
    """
    expected = tuple(entry for entry in gates.gates if entry.phase == report.phase)
    if (
        report.phase not in gates.phases
        or tuple(o.entry for o in report.outcomes) != expected
    ):
        raise ValueError("Gate phase outcomes do not match the declared manifest.")
    return {
        "schema_version": 1,
        "gates_manifest_sha256": _canonical_sha256(_gates_manifest_payload(gates)),
        "phase": report.phase,
        "outcomes": [_outcome_record(outcome) for outcome in report.outcomes],
    }


def _outcome_record(outcome: GateOutcome) -> dict[str, object]:
    """One outcome as a phase payload carries it.

    :func:`gate_phase_report_payload` writes it, and
    :meth:`GateBatteryRun.record_phase` compares a stage's outcome by it
    (:func:`_same_outcome`), so the comparison covers every field a phase
    payload carries.
    """

    return {
        "id": outcome.entry.id,
        **outcome.to_payload(),
        "result_name": outcome.result.name if outcome.result is not None else None,
        "evidence_sha256": outcome.evidence_sha256,
    }


def _same_outcome(left: GateOutcome, right: GateOutcome) -> bool:
    """Whether two outcomes carry the same verdict, as a phase payload holds it.

    A comparison of content, not identity, so an outcome carried through
    :func:`gate_phase_report_payload` and back is still the same outcome.
    """

    return _canonical_json_bytes(_outcome_record(left)) == _canonical_json_bytes(
        _outcome_record(right)
    )


def gate_phase_report_from_payload(
    payload: Mapping[str, object], *, gates: GatesManifest
) -> GatePhaseReport:
    """Validate stored outcomes against current entries before report replay."""
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported gate phase report schema.")
    if payload.get("gates_manifest_sha256") != _canonical_sha256(
        _gates_manifest_payload(gates)
    ):
        raise ValueError("Stored gate report has a different gate manifest.")
    phase = payload.get("phase")
    if phase not in gates.phases:
        raise ValueError("Stored gate report has an undeclared phase.")
    entries = tuple(entry for entry in gates.gates if entry.phase == phase)
    rows = payload.get("outcomes")
    if not isinstance(rows, list) or len(rows) != len(entries):
        raise ValueError("Stored gate report outcomes do not cover its phase.")
    outcomes = []
    for entry, row in zip(entries, rows, strict=True):
        if not isinstance(row, Mapping) or any(
            row.get(key) != getattr(entry, key)
            for key in ("id", "gate", "phase", "criticality")
        ):
            raise ValueError("Stored gate report outcomes differ from its manifest.")
        status = GateStatus(row["status"])
        result = None
        if status in (GateStatus.PASSED, GateStatus.FAILED):
            result = GateResult(
                name=str(row["result_name"]),
                passed=status is GateStatus.PASSED,
                failures=tuple(row["failures"]),
                details=dict(row["details"]),
            )
        outcomes.append(
            GateOutcome(
                entry=entry,
                status=status,
                result=result,
                reason=row.get("reason"),
                evidence_sha256=row.get("evidence_sha256"),
            )
        )
    return GatePhaseReport(phase=str(phase), outcomes=tuple(outcomes))


def _evaluate_gate(name: str, evaluator: Callable[[], GateResult]) -> GateResult:
    """Run one evaluator, failing closed on any misbehaviour.

    The one fail-closed wrapper for every battery, shared with the legacy UK
    terminal report: a raising evaluator becomes a failed result (the batch
    must keep evaluating — a crash that masked the remaining gates would
    hide exactly the failures the battery exists to surface), and a result
    under the wrong name fails rather than letting one gate impersonate
    another.
    """

    try:
        result = evaluator()
    except Exception as exc:  # noqa: BLE001 - the batch must keep evaluating
        return GateResult(
            name=name,
            passed=False,
            failures=(
                f"Gate evaluation failed closed with {type(exc).__name__}: {exc}",
            ),
            details={
                "evaluation_error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            },
        )
    if not isinstance(result, GateResult):
        return GateResult(
            name=name,
            passed=False,
            failures=(
                "Gate evaluation failed closed because the evaluator did not "
                "return GateResult.",
            ),
            details={"returned_type": type(result).__name__},
        )
    if result.name != name:
        return GateResult(
            name=name,
            passed=False,
            failures=(
                f"Gate evaluator returned name {result.name!r}, expected {name!r}.",
            ),
            details={"returned_gate": result.name},
        )
    return result


def run_conditions(
    gates: GatesManifest, conditions: Mapping[str, bool] | None
) -> dict[str, bool]:
    """The run's conditions, checked against the ones ``gates`` uses.

    A run states exactly the conditions its manifest's entries apply under
    (``applies_when``), each as a bool: a missing one is refused, because a
    condition the run forgot must neither excuse an entry nor apply it
    silently, and so is one no entry uses, which governs nothing. A manifest
    that uses none takes ``None`` or an empty mapping.

    Returns:
        The conditions, sorted by name.

    Raises:
        TypeError: If ``conditions`` is not a mapping of names to bools.
        ValueError: If a condition the manifest uses is missing, or one it
            does not use is given.
    """

    given = {} if conditions is None else conditions
    if not isinstance(given, Mapping):
        raise TypeError(
            f"conditions must map condition names to bools, got {type(given).__name__}."
        )
    for name, value in given.items():
        if not isinstance(name, str) or not isinstance(value, bool):
            raise TypeError(
                f"conditions must map condition names to bools; got {name!r}: "
                f"{value!r}."
            )
    used: dict[str, list[str]] = {}
    for entry in gates.gates:
        if entry.applies_when is not None:
            used.setdefault(entry.applies_when.condition, []).append(entry.id)
    missing = sorted(set(used) - set(given))
    if missing:
        raise ValueError(
            f"the run states no value for condition(s) {missing}, which "
            f"{sorted(entry_id for name in missing for entry_id in used[name])} "
            "apply under; a run states every condition its manifest uses."
        )
    unknown = sorted(set(given) - set(used))
    if unknown:
        raise ValueError(
            f"condition(s) {unknown} are not used by any entry of the "
            f"{gates.country!r} gate manifest, so they would govern nothing."
        )
    return dict(sorted(given.items()))


def _run_waivers(
    gates: GatesManifest, waivers: Mapping[str, Sequence[str]] | None
) -> dict[str, tuple[str, ...]]:
    """A run's waivers, checked against ``gates``, sorted by entry id.

    Each names an entry the manifest declares ``waivable``, with at least one
    flag or reason, each a non-empty string. The check does not depend on the
    run's conditions: :class:`GateBatteryRun` checks every waiver, then drops
    those whose entry does not apply on the run.

    Raises:
        TypeError: If ``waivers`` is not a mapping of entry ids to sequences
            of strings.
        ValueError: If a waiver names an undeclared or unwaivable entry, or
            gives no flag, or an empty one.
    """

    given = {} if waivers is None else waivers
    if not isinstance(given, Mapping):
        raise TypeError(
            f"waivers must map entry ids to flags, got {type(given).__name__}."
        )
    declared = {entry.id: entry for entry in gates.gates}
    stated: dict[str, tuple[str, ...]] = {}
    for entry_id, flags in sorted(given.items()):
        if isinstance(flags, str) or not isinstance(flags, Sequence):
            raise TypeError(
                f"waiver of {entry_id!r} must be a sequence of flags or reasons, "
                f"got {flags!r}."
            )
        entry = declared.get(entry_id)
        if entry is None:
            raise ValueError(
                f"a waiver names {entry_id!r}, which the {gates.country!r} gate "
                "manifest does not declare."
            )
        if not entry.waivable:
            raise ValueError(
                f"a waiver names {entry_id!r}, which is not declared waivable."
            )
        if not flags or not all(
            isinstance(flag, str) and flag.strip() for flag in flags
        ):
            raise ValueError(
                f"waiver of {entry_id!r} must give at least one non-empty flag "
                f"or reason, got {list(flags)!r}."
            )
        stated[entry_id] = tuple(flags)
    return stated


def _exemption(entry: GateSelectionSpec, conditions: Mapping[str, bool]) -> str | None:
    """Why ``entry`` does not apply on this run, or ``None`` when it does.

    A declared ``not_applicable`` holds on every run; an ``applies_when``
    entry is exempt on a run whose condition is false, with the condition's
    ``otherwise`` reason. ``conditions`` has been checked by
    :func:`run_conditions`.
    """

    if entry.not_applicable is not None:
        return entry.not_applicable
    if entry.applies_when is not None and not conditions[entry.applies_when.condition]:
        return entry.applies_when.otherwise
    return None


def _check_conditional_outcome(outcome: GateOutcome, exemption: str | None) -> None:
    """Refuse an ``applies_when`` entry's outcome that disagrees with the run.

    The run's conditions decide whether such an entry applies, so an outcome
    from elsewhere (a stage, another process) must say ``not_applicable``,
    with the condition's reason, exactly when its condition is false. Entries
    without ``applies_when`` are left as they were.
    """

    entry = outcome.entry
    if entry.applies_when is None:
        return
    if exemption is not None:
        if outcome.status is not GateStatus.NOT_APPLICABLE or (
            outcome.reason != exemption
        ):
            raise ValueError(
                f"entry {entry.id!r} does not apply on this run (condition "
                f"{entry.applies_when.condition!r} is false), but its outcome "
                f"is {outcome.status.value!r}: {outcome.reason!r}."
            )
    elif outcome.status is GateStatus.NOT_APPLICABLE:
        raise ValueError(
            f"entry {entry.id!r} applies on this run (condition "
            f"{entry.applies_when.condition!r} is true), but its outcome is "
            f"not_applicable: {outcome.reason!r}."
        )


def _resolve_entry(
    entry: GateSelectionSpec,
    context: EvidenceContext,
    registry: Mapping[str, GateBinding],
    conditions: Mapping[str, bool],
) -> GateOutcome:
    exemption = _exemption(entry, conditions)
    if exemption is not None:
        return GateOutcome(
            entry=entry,
            status=GateStatus.NOT_APPLICABLE,
            reason=exemption,
        )
    binding = registry.get(entry.gate)
    if binding is None:
        return GateOutcome(
            entry=entry,
            status=GateStatus.EVIDENCE_ABSENT,
            reason=f"no implementation registered for gate {entry.gate!r}",
        )
    missing = sorted(
        binding.required_artifacts(entry.parameters) - set(context.artifacts)
    )
    if binding.requires_frame(entry.parameters) and context.frame is None:
        missing.insert(0, "frame")
    if missing:
        return GateOutcome(
            entry=entry,
            status=GateStatus.EVIDENCE_ABSENT,
            reason=f"missing evidence: {', '.join(missing)}",
        )
    result = _evaluate_gate(
        entry.gate, lambda: binding.evaluate(context, entry.parameters)
    )
    evidence_sha256: str | None = None
    try:
        payload = binding.evidence_payload(context, entry.parameters)
        if payload is not None:
            evidence_sha256 = _canonical_sha256(payload)
    except Exception as exc:  # noqa: BLE001 - unattestable evidence fails closed
        evidence_error = {
            "evidence_error": {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        }
        if result.passed:
            result = GateResult(
                name=entry.gate,
                passed=False,
                failures=(
                    "Gate passed but its evidence could not be attested: "
                    f"{type(exc).__name__}: {exc}",
                ),
                details=evidence_error,
            )
        else:
            # A failed gate keeps its own failures and details and says its
            # evidence was never attested too. Without the mark, a waiver
            # would excuse the failure as one its gate measured
            # (_measured_failure), and the report would ship without an
            # evidence_sha256 line for it or anything saying why.
            result = GateResult(
                name=entry.gate,
                passed=False,
                failures=(
                    *result.failures,
                    "Gate failed and its evidence could not be attested: "
                    f"{type(exc).__name__}: {exc}",
                ),
                details={**dict(result.details), **evidence_error},
            )
    return GateOutcome(
        entry=entry,
        status=GateStatus.PASSED if result.passed else GateStatus.FAILED,
        result=result,
        evidence_sha256=evidence_sha256,
    )


def validate_gate_parameters(
    gates: GatesManifest,
    registry: Mapping[str, GateBinding],
) -> None:
    """Refuse declared parameters outside their binding's vocabulary.

    The entry-level schema check (``GateSelectionSpec.from_mapping``) closes
    the world one level up; this closes it inside ``parameters``, where the
    same argument applies: a key the binding cannot route would ship inside
    ``policy_sha256`` while governing nothing — declared intent with no
    effect on the verdict. Runs over the whole manifest so a typo in any
    phase surfaces before the first gate does.

    Entries whose gate has no binding are skipped: they resolve to
    ``evidence_absent`` and run nothing, so their parameters govern nothing
    *visibly*. A binding that does not declare ``parameter_keys`` accepts no
    parameters — fail closed, never fail open.

    Raises:
        ValueError: Naming the first offending entry and its unknown keys.
    """

    for entry in gates.gates:
        binding = registry.get(entry.gate)
        if binding is None:
            continue
        allowed = getattr(binding, "parameter_keys", frozenset())
        unknown = sorted(set(entry.parameters) - set(allowed))
        if unknown:
            raise ValueError(
                f"gate entry {entry.id!r} declares parameters {unknown} that "
                f"the {entry.gate!r} binding does not route; vocabulary: "
                f"{sorted(allowed)}. A silently ignored parameter would sit "
                "inside policy_sha256 while governing nothing."
            )


def evaluate_phase(
    gates: GatesManifest,
    phase: str,
    context: EvidenceContext,
    *,
    registry: Mapping[str, GateBinding] = DEFAULT_REGISTRY,
    conditions: Mapping[str, bool] | None = None,
) -> GatePhaseReport:
    """Evaluate every gate the manifest binds to ``phase``, in one batch.

    Never raises on a gate failure and never stops early: every entry in the
    phase resolves to exactly one outcome, misbehaving evaluators fail
    closed, and blocking is the caller's decision — downstream of
    persistence, via :class:`GateBatteryRun`. ``conditions`` are the run's
    (:func:`run_conditions`): an entry whose condition is false resolves
    ``not_applicable`` without evaluating.

    Raises:
        ValueError: If ``phase`` is not in the manifest's declared order, if
            any entry declares parameters outside its binding's vocabulary
            (:func:`validate_gate_parameters`), or if ``conditions`` are not
            the ones the manifest uses — configuration errors, not gate
            verdicts.
    """

    if phase not in gates.phases:
        raise ValueError(
            f"phase {phase!r} is not in the declared order {list(gates.phases)}."
        )
    validate_gate_parameters(gates, registry)
    stated = run_conditions(gates, conditions)
    outcomes = tuple(
        _resolve_entry(entry, context, registry, stated)
        for entry in gates.gates
        if entry.phase == phase
    )
    return GatePhaseReport(phase=phase, outcomes=outcomes)


def evaluate_entries(
    gates: GatesManifest,
    entry_ids: Sequence[str],
    context: EvidenceContext,
    *,
    registry: Mapping[str, GateBinding],
    conditions: Mapping[str, bool] | None = None,
) -> tuple[GateOutcome, ...]:
    """Evaluate the named entries at the stage where their gates run.

    The stage-level counterpart of :func:`evaluate_phase`, for a build that
    gates a stage as soon as it finishes instead of batching a whole phase at
    its boundary: the build keeps failing fast, and each gate sees its own
    stage's evidence. Each entry resolves exactly as it would in the batch —
    its binding, its named evidence gaps, fail-closed evaluation and its
    evidence digest — and the whole manifest's parameters are validated
    first, so a typo in any entry surfaces before the first gate runs.

    Prefer :meth:`GateBatteryRun.evaluate_entries`, which uses the run's
    registry. ``registry`` has no default here: a stage that fell back to
    :data:`DEFAULT_REGISTRY` would record a named gap for every gate only its
    country binds, and a dev build would continue where the batch blocks.

    Never raises on a gate failure. Whether the build stops is the caller's
    call (:func:`blocking_outcomes`), and :func:`assemble_phase_report`
    gathers the outcomes into the phase's report. ``conditions`` are the
    run's, as :func:`evaluate_phase` takes them.

    Returns:
        One outcome per requested id, in the requested order.

    Raises:
        TypeError: If ``entry_ids`` is one string rather than a sequence.
        ValueError: If no id is given, an id repeats or is not declared, an
            entry's phase is not in the declared order, an entry declares
            parameters outside its binding's vocabulary, or ``conditions``
            are not the ones the manifest uses.
    """

    if isinstance(entry_ids, str):
        raise TypeError("entry_ids must be a sequence of entry ids, not one string.")
    requested = tuple(entry_ids)
    if not requested:
        raise ValueError("evaluate_entries needs at least one entry id.")
    repeated = sorted(
        {entry_id for entry_id in requested if requested.count(entry_id) > 1}
    )
    if repeated:
        raise ValueError(f"entry id(s) {repeated} are requested more than once.")
    declared = {entry.id: entry for entry in gates.gates}
    unknown = sorted(set(requested) - set(declared))
    if unknown:
        raise ValueError(
            f"entry id(s) {unknown} are not declared in the "
            f"{gates.country!r} gate manifest."
        )
    for entry_id in requested:
        if declared[entry_id].phase not in gates.phases:
            raise ValueError(
                f"entry {entry_id!r} binds to phase {declared[entry_id].phase!r}, "
                f"which is not in the declared order {list(gates.phases)}."
            )
    validate_gate_parameters(gates, registry)
    stated = run_conditions(gates, conditions)
    return tuple(
        _resolve_entry(declared[entry_id], context, registry, stated)
        for entry_id in requested
    )


def _unreached_reason(blocked_by: str, phase: str) -> str:
    """The reason an entry left behind by an early block carries.

    :func:`assemble_phase_report` writes it and
    :meth:`GateBatteryRun.record_phase` regenerates it to check the named
    blocker, so the two cannot drift apart.
    """

    return (
        f"not reached: {blocked_by!r} blocked phase {phase!r} before this "
        "entry's stage ran"
    )


def assemble_phase_report(
    gates: GatesManifest,
    phase: str,
    outcomes: Iterable[GateOutcome],
    *,
    blocked_by: str | None = None,
    unreached: Collection[str] = (),
    release_candidate: bool | None = None,
    synthetic_smoke: bool = False,
    conditions: Mapping[str, bool] | None = None,
    waived: Collection[str] = (),
    reduced_build: ReducedBuild | None = None,
) -> GatePhaseReport:
    """Assemble one phase's report from outcomes evaluated at their stages.

    Gathers the outcomes :func:`evaluate_entries` returned across a phase's
    stages into the :class:`GatePhaseReport` :func:`evaluate_phase` would have
    returned: one outcome per declared entry, in manifest order. An entry
    declared ``not_applicable``, or whose ``applies_when`` condition is false
    under the run's ``conditions`` (:func:`run_conditions`), never runs, so
    when it has no outcome it gets its reviewed one here; an outcome given for
    an ``applies_when`` entry must agree with the conditions (exempt exactly
    when its condition is false). The report goes through
    :meth:`GateBatteryRun.record_phase` and :func:`gate_phase_report_payload`
    like any phase, so it can also be carried to another process.

    A phase whose build stopped at a blocking stage names that entry in
    ``blocked_by``, and names in ``unreached`` the entries whose stages never
    ran. Those become ``unreached``, with a reason naming ``blocked_by``; any
    other entry without an outcome is refused, so a stage's dropped outcomes
    cannot read as never reached. This extends what ``unreached`` means: an
    earlier phase blocked, or an earlier stage of the same phase did.
    Recording such a phase sets ``blocked_at_phase``.

    Whether an outcome blocks depends on the run's posture, so an early block
    needs it: ``release_candidate`` and ``synthetic_smoke`` must be the ones
    the recording :class:`GateBatteryRun` is constructed with, ``waived`` its
    waived entries, ``reduced_build`` its reduction, and ``blocked_by`` must
    be among :func:`blocking_outcomes` under them.
    :meth:`GateBatteryRun.record_phase` checks the named entry again against
    the run's own posture.

    Raises:
        TypeError: If ``unreached`` is one string rather than a collection.
        ValueError: If ``phase`` is not declared; ``conditions`` are not the
            ones the manifest uses; an outcome resolves an entry this
            manifest does not declare in ``phase``, as it stands; an entry
            has two outcomes; an outcome is already ``unreached``; an
            ``applies_when`` entry's outcome disagrees with the conditions;
            ``unreached`` repeats an id, names an entry that is not declared
            in ``phase``, does not apply on this run or has an outcome, or is
            given without ``blocked_by``; an entry that runs has neither an
            outcome nor a place in ``unreached``; or ``blocked_by`` is given
            without ``release_candidate``, names an entry with no outcome
            here, or names one that does not block under the given posture.
    """

    if phase not in gates.phases:
        raise ValueError(
            f"phase {phase!r} is not in the declared order {list(gates.phases)}."
        )
    stated = run_conditions(gates, conditions)
    declared = tuple(entry for entry in gates.gates if entry.phase == phase)
    declared_by_id = {entry.id: entry for entry in declared}
    exemptions = {entry.id: _exemption(entry, stated) for entry in declared}
    resolved: dict[str, GateOutcome] = {}
    for outcome in outcomes:
        entry_id = outcome.entry.id
        if declared_by_id.get(entry_id) != outcome.entry:
            raise ValueError(
                f"the outcome for {entry_id!r} does not resolve an entry the "
                f"manifest declares in phase {phase!r}."
            )
        if entry_id in resolved:
            raise ValueError(f"entry {entry_id!r} has more than one outcome.")
        if outcome.status is GateStatus.UNREACHED:
            raise ValueError(
                f"entry {entry_id!r} is already unreached; only the assembly "
                "marks the entries a block left behind."
            )
        _check_conditional_outcome(outcome, exemptions[entry_id])
        resolved[entry_id] = outcome
    if isinstance(unreached, str):
        raise TypeError("unreached must be a collection of entry ids, not one string.")
    never_ran = tuple(unreached)
    repeated = sorted(
        {entry_id for entry_id in never_ran if never_ran.count(entry_id) > 1}
    )
    if repeated:
        raise ValueError(f"unreached names {repeated} more than once.")
    for entry_id in never_ran:
        entry = declared_by_id.get(entry_id)
        if entry is None:
            raise ValueError(
                f"unreached names {entry_id!r}, which is not declared in phase "
                f"{phase!r}."
            )
        if entry.not_applicable is not None:
            raise ValueError(
                f"unreached names {entry_id!r}, which is declared "
                "not_applicable and keeps its reviewed reason."
            )
        if exemptions[entry_id] is not None:
            raise ValueError(
                f"unreached names {entry_id!r}, which does not apply on this "
                "run and keeps its reviewed reason."
            )
        if entry_id in resolved:
            raise ValueError(f"unreached names {entry_id!r}, which has an outcome.")
    if blocked_by is None:
        if never_ran:
            raise ValueError(
                f"unreached names {sorted(never_ran)} without blocked_by; only an "
                "early block leaves entries unreached."
            )
    else:
        if release_candidate is None:
            raise ValueError(
                "an early block needs the run's posture: pass release_candidate "
                "(and synthetic_smoke) with blocked_by."
            )
        blocker = resolved.get(blocked_by)
        if blocker is None:
            raise ValueError(
                f"blocked_by names {blocked_by!r}, which has no outcome in "
                f"phase {phase!r}."
            )
        if not blocking_outcomes(
            (blocker,),
            release_candidate=release_candidate,
            synthetic_smoke=synthetic_smoke,
            waived=waived,
            reduced_build=reduced_build,
        ):
            posture = (
                "synthetic smoke build"
                if synthetic_smoke
                else "release candidate"
                if release_candidate
                else "dev build"
            )
            waiver = " and the run waives it" if blocked_by in frozenset(waived) else ""
            size = (
                " and declares size_dependent on a reduced build"
                if reduced_build_record(blocker, reduced_build=reduced_build)
                is not None
                else ""
            )
            raise ValueError(
                f"entry {blocked_by!r} cannot have blocked phase {phase!r}: it "
                f"is {blocker.entry.criticality} with status "
                f"{blocker.status.value!r}{waiver}{size}, which does not block "
                f"a {posture}."
            )
    missing = [
        entry.id
        for entry in declared
        if entry.id not in resolved
        and exemptions[entry.id] is None
        and entry.id not in never_ran
    ]
    if missing:
        raise ValueError(
            f"phase {phase!r} has no outcome for {missing}. A phase that "
            "stopped early names the entry that blocked it (blocked_by) and "
            "the entries that never ran (unreached)."
        )
    # Every entry that runs has an outcome or is named in unreached by now,
    # and unreached is empty without blocked_by.
    unreached_reason = (
        _unreached_reason(blocked_by, phase) if blocked_by is not None else None
    )
    assembled = []
    for entry in declared:
        exemption = exemptions[entry.id]
        if entry.id in resolved:
            assembled.append(resolved[entry.id])
        elif exemption is not None:
            assembled.append(
                GateOutcome(
                    entry=entry,
                    status=GateStatus.NOT_APPLICABLE,
                    reason=exemption,
                )
            )
        else:
            assembled.append(
                GateOutcome(
                    entry=entry, status=GateStatus.UNREACHED, reason=unreached_reason
                )
            )
    return GatePhaseReport(phase=phase, outcomes=tuple(assembled))


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------


def part_manifest(gates: GatesManifest, part: str) -> GatesManifest:
    """The manifest of one part of a check file.

    A :class:`GateBatteryRun` runs one manifest, each stage once and in
    order, so a build tool that evaluates one part of its country's
    ``checks.json`` runs that part's manifest: the stages the file declares
    for the part, in declared order, and the entries naming them, in file
    order. ``policy`` gains ``; part <part>``, so each part has its own
    ``gates_manifest_sha256``, ``policy_sha256`` and ``spec_fingerprint`` to
    pin. No code holds a table of a part's entry ids: the file records them.

    Raises:
        ValueError: If no declared stage names ``part``.
    """

    if part not in gates.parts:
        raise ValueError(
            f"{gates.country.upper()} checks.json declares no part {part!r}; "
            f"its parts are {list(gates.parts)}."
        )
    phases = tuple(stage for stage in gates.phases if stage.split(".", 1)[0] == part)
    return GatesManifest(
        country=gates.country,
        version=gates.version,
        policy=f"{gates.policy}; part {part}",
        phases=phases,
        gates=tuple(entry for entry in gates.gates if entry.phase in phases),
    )


# ---------------------------------------------------------------------------
# The battery run
# ---------------------------------------------------------------------------


class BlockingMode(enum.Enum):
    """What a blocked phase does to the build's artifact."""

    #: Publications: nothing is written downstream of a block (the UK and US
    #: national releases — the H5 write sits after ``enforce``).
    BLOCKS_ARTIFACT = "blocks_artifact"
    #: Intermediates: the artifact is written anyway and the manifest records
    #: the verdict (the US pool builder — a pool with a failed agreement gate
    #: is still worth keeping, it just is not ready).
    MARKS_ARTIFACT = "marks_artifact"


class GateBatteryBlockedError(RuntimeError):
    """A phase's release-blocking gates stopped the build.

    Raised by :meth:`GateBatteryRun.enforce` only after the full report —
    including the block itself — is on disk.
    """

    def __init__(
        self,
        phase: str,
        failures: Sequence[str],
        report_path: Path,
        *,
        blocking_gate_ids: Sequence[str] = (),
    ) -> None:
        self.phase = phase
        self.failures = tuple(failures)
        self.report_path = report_path
        #: The ids of the gates that blocked (empty when the raiser did not say).
        self.blocking_gate_ids = tuple(blocking_gate_ids)
        lines = "\n".join(f"  - {line}" for line in self.failures)
        super().__init__(
            f"Gate battery blocked at phase {phase!r} (report: {report_path}):\n{lines}"
        )


class GateBatteryRun:
    """One build's battery: the declared gates, their outcomes, the report.

    Phases run in the manifest's declared order, each through
    :meth:`run_phase` (which persists the full report before returning) and
    then :meth:`enforce` (which blocks — or marks — strictly after
    persistence). Once a phase blocks, no later phase may run: the remaining
    entries stay ``unreached`` in the report, which is the truth, except any
    whose stage had already run, in this run (:meth:`evaluate_entries`) or in
    another process whose outcomes it carries (:meth:`carry_outcomes`), which
    keeps the outcome that stage produced. A phase evaluated elsewhere — at
    its stages, or in another process — is persisted with
    :meth:`record_phase` instead of :meth:`run_phase`.

    A posture that must keep going past failed gates (an evidence build, a
    dry run) runs every phase and never calls :meth:`enforce`: nothing is
    marked blocked, every phase is recorded, and the report stays
    unshippable while a release-blocking entry has not passed, unless the
    run waives a failure its gate measured.

    Args:
        gates: The country's gate manifest.
        release_id: Identity of the build the report attests.
        report_path: Where the report JSON lives; written atomically at
            every phase boundary.
        release_candidate: Whether this build may ship. Release candidates
            cannot excuse absent evidence; dev builds record it and
            continue.
        registry: Gate bindings; defaults to :data:`DEFAULT_REGISTRY`.
        release_evidence: Digests of release inputs the gates themselves do
            not consume but the release contract links (for the UK, the
            calibration-diagnostics digest). Carried in the report and its
            attestation, so the linkage survives the build that attested
            it.
        conditions: The run's value of each condition its manifest's
            entries apply under (``applies_when``), exactly those
            (:func:`run_conditions`). An entry whose condition is false
            resolves ``not_applicable`` with the condition's reason and never
            evaluates. Carried in the report and its attestation when the
            manifest uses any.
        waivers: The entries the build waives, each with the flags or
            reasons that waive it. Each must be declared ``waivable``. A
            waived entry's measured failure is recorded as ``failed`` and
            neither blocks (:func:`blocking_outcomes`) nor keeps the report
            from shipping, as an allow flag lets a build go on today. A
            failure the battery failed closed, and absent evidence, are not
            waived. A waiver of an entry that does not apply on this run
            (its ``applies_when`` condition is false) is checked like any
            other and then dropped, since it would excuse nothing: the run
            neither applies nor records it. Carried in the report and its
            attestation when any is in force.
        reduced_build: The run's reduction (:class:`ReducedBuild`) when it
            holds fewer households than a full build, or ``None``. A reduced
            run is never a release candidate. On it, a failure its gate
            measured on an entry declaring ``size_dependent`` is recorded as
            ``failed`` and does not block; the report names the reduction and
            gives each such entry the class and reason it declares
            (:func:`reduced_build_record`). Carried in the report and its
            attestation only on a reduced run.
    """

    def __init__(
        self,
        gates: GatesManifest,
        *,
        release_id: str,
        report_path: Path | str,
        release_candidate: bool,
        registry: Mapping[str, GateBinding] = DEFAULT_REGISTRY,
        release_evidence: Mapping[str, str] | None = None,
        synthetic_smoke: bool = False,
        conditions: Mapping[str, bool] | None = None,
        waivers: Mapping[str, Sequence[str]] | None = None,
        reduced_build: ReducedBuild | None = None,
    ) -> None:
        if not isinstance(release_id, str) or not release_id.strip():
            raise ValueError("release_id must be a non-empty string.")
        if synthetic_smoke and release_candidate:
            raise ValueError("a synthetic smoke build cannot be a release candidate.")
        if _require_reduced_build(reduced_build) is not None and release_candidate:
            raise ValueError("a reduced build cannot be a release candidate.")
        self._reduced_build = reduced_build
        self._synthetic_smoke = bool(synthetic_smoke)
        validate_gate_parameters(gates, registry)
        self._conditions = run_conditions(gates, conditions)
        # Every waiver is checked, then only those whose entry applies on this
        # run are kept: a waiver of an entry the run's conditions exempt
        # excuses nothing, so it neither acts nor enters the report's record.
        declared = {entry.id: entry for entry in gates.gates}
        self._waivers = {
            entry_id: flags
            for entry_id, flags in _run_waivers(gates, waivers).items()
            if _exemption(declared[entry_id], self._conditions) is None
        }
        evidence = dict(release_evidence or {})
        for key, value in evidence.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("release_evidence keys must be non-empty strings.")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"release_evidence[{key!r}] must be a non-empty string digest."
                )
        self._gates = gates
        self._release_id = release_id
        self._report_path = Path(report_path)
        self._release_candidate = bool(release_candidate)
        self._registry = dict(registry)
        self._release_evidence = dict(sorted(evidence.items()))
        self._gates_manifest_sha256 = _canonical_sha256(
            _gates_manifest_payload(self._gates)
        )
        self._spec_fingerprint = compute_composition_fingerprint(
            (self._gates_manifest_sha256,)
        )
        self._phase_reports: dict[str, GatePhaseReport] = {}
        self._blocked_at_phase: str | None = None
        # The outcome of each entry evaluated at its stage, by id: by this run
        # (evaluate_entries) or by another process whose outcomes it carries
        # (carry_outcomes). Each entry is evaluated once, and record_phase
        # refuses a phase that marks one of them unreached or carries another
        # outcome for it. Until its phase is recorded, the report carries it
        # in place of unreached.
        self._stage_outcomes: dict[str, GateOutcome] = {}

    @property
    def report_path(self) -> Path:
        return self._report_path

    @property
    def blocked_at_phase(self) -> str | None:
        return self._blocked_at_phase

    @property
    def conditions(self) -> Mapping[str, bool]:
        """The run's conditions, by name (empty when its manifest uses none)."""

        return MappingProxyType(self._conditions)

    @property
    def waivers(self) -> Mapping[str, tuple[str, ...]]:
        """The waived entries that apply on this run, each with the flags or
        reasons that waive it."""

        return MappingProxyType(self._waivers)

    @property
    def reduced_build(self) -> ReducedBuild | None:
        """The run's reduction, or ``None`` for a full-size run."""

        return self._reduced_build

    def size_dependence(self, entry_id: str) -> SizeDependence | None:
        """Why this run lets a failure of ``entry_id`` through, or ``None``
        where it blocks: the size dependence the entry declares, on a reduced
        run.

        It reads the entry, not an outcome, so a tool can ask it for what it
        writes beside the entry's own failures. A failure the entry's gate
        did not measure still blocks (:func:`reduced_build_record`).

        Raises:
            KeyError: The run's manifest declares no such entry.
        """

        for entry in self._gates.gates:
            if entry.id == entry_id:
                return _size_dependence_on(entry, reduced_build=self._reduced_build)
        raise KeyError(f"the run's manifest declares no entry {entry_id!r}.")

    def blocking_outcomes(
        self, outcomes: Iterable[GateOutcome]
    ) -> tuple[GateOutcome, ...]:
        """:func:`blocking_outcomes` under this run's posture, waivers and
        reduction.

        What a build that gates stage by stage asks of the outcomes
        :meth:`evaluate_entries` just returned, so it stops exactly where
        :meth:`enforce` would have.
        """

        return blocking_outcomes(
            outcomes,
            release_candidate=self._release_candidate,
            synthetic_smoke=self._synthetic_smoke,
            waived=self._waivers,
            reduced_build=self._reduced_build,
        )

    @property
    def phases_evaluated(self) -> tuple[str, ...]:
        return tuple(self._phase_reports)

    @property
    def stage_outcomes(self) -> Mapping[str, GateOutcome]:
        """The outcome of each entry evaluated at its stage, by id: by this
        run (:meth:`evaluate_entries`) or by another process whose outcomes it
        carries (:meth:`carry_outcomes`)."""

        return MappingProxyType(self._stage_outcomes)

    def phase_report(self, phase: str) -> GatePhaseReport:
        """The evaluated report for ``phase``; refuses a phase that has not run."""

        try:
            return self._phase_reports[phase]
        except KeyError:
            raise ValueError(
                f"phase {phase!r} has not run; evaluated: {list(self._phase_reports)}."
            ) from None

    def _next_phase(self) -> str | None:
        for phase in self._gates.phases:
            if phase not in self._phase_reports:
                return phase
        return None

    @property
    def gates_manifest_sha256(self) -> str:
        """Canonical digest of the scoped manifest this run attests."""

        return self._gates_manifest_sha256

    @property
    def spec_fingerprint(self) -> str:
        """Composition fingerprint derived from the manifest digest."""

        return self._spec_fingerprint

    @property
    def policy_sha256(self) -> str:
        """Canonical digest of the declared gate policy entries."""

        return self._policy_sha256()

    def run_phase(self, phase: str, context: EvidenceContext) -> GatePhaseReport:
        """Evaluate one phase and persist the full report before returning.

        Raises:
            ValueError: If a phase runs out of declared order, re-runs, or
                runs after a block — each would make the persisted
                ``unreached`` placeholders a lie — or if this run holds a
                stage's outcome for one of its entries, evaluated here or
                carried in, which the batch would evaluate again.
        """

        if self._blocked_at_phase is not None:
            raise ValueError(
                f"battery blocked at phase {self._blocked_at_phase!r}; no "
                "later phase may run."
            )
        expected = self._next_phase()
        if expected is None:
            raise ValueError("every declared phase has already run.")
        if phase != expected:
            raise ValueError(
                f"phase {phase!r} is out of order; expected {expected!r} "
                f"(declared order {list(self._gates.phases)})."
            )
        staged = sorted(
            entry_id
            for entry_id, outcome in self._stage_outcomes.items()
            if outcome.entry.phase == phase
        )
        if staged:
            raise ValueError(
                f"this run has already evaluated {staged} at their stages, "
                "here or in a process whose outcomes it carries; assemble "
                f"phase {phase!r} from their outcomes (assemble_phase_report) "
                "and record it with record_phase."
            )
        report = evaluate_phase(
            self._gates,
            phase,
            context,
            registry=self._registry,
            conditions=self._conditions,
        )
        self.record_phase(report)
        return report

    def evaluate_entries(
        self, entry_ids: Sequence[str], context: EvidenceContext
    ) -> tuple[GateOutcome, ...]:
        """Evaluate named entries at their stages, with this run's registry.

        The stage-level counterpart of :meth:`run_phase`: the module-level
        :func:`evaluate_entries` over this run's manifest and registry, so a
        stage cannot evaluate against another registry than the one the run
        was armed with. It writes no report itself, but the run keeps each
        outcome and evaluates each entry once, so a stage cannot evaluate a
        gate again and keep the outcome it prefers. Until the entry's phase is
        recorded, the report the run writes carries that outcome in place of
        ``unreached``, so a block in an earlier phase cannot record the gate as
        never reached; it counts toward ``shippable`` only once its phase is
        recorded. :meth:`record_phase` refuses a phase that marks one of
        these entries ``unreached`` or carries another outcome for it. The
        phase's report is assembled with :func:`assemble_phase_report`, under
        this run's posture, and recorded with :meth:`record_phase`. An entry
        whose outcome the run carries from another process
        (:meth:`carry_outcomes`) was evaluated there, so it is refused here
        too.

        Raises:
            ValueError: If the battery has blocked, an entry belongs to a
                phase already recorded, this run already holds an entry's
                outcome, evaluated here or carried in, or as
                :func:`evaluate_entries` raises. A refused call evaluates none
                of its entries.
        """

        if self._blocked_at_phase is not None:
            raise ValueError(
                f"battery blocked at phase {self._blocked_at_phase!r}; no "
                "later stage may run."
            )
        if not isinstance(entry_ids, str):
            phases = {entry.id: entry.phase for entry in self._gates.gates}
            recorded = sorted(
                {
                    phases[entry_id]
                    for entry_id in entry_ids
                    if phases.get(entry_id) in self._phase_reports
                }
            )
            if recorded:
                raise ValueError(
                    f"phase(s) {recorded} have already been recorded; their "
                    "entries cannot be evaluated again."
                )
            evaluated = sorted(
                {entry_id for entry_id in entry_ids if entry_id in self._stage_outcomes}
            )
            if evaluated:
                raise ValueError(
                    f"this run has already evaluated {evaluated}; each entry is "
                    "evaluated once, here or in a process whose outcomes the "
                    "run carries, and its phase records that outcome."
                )
        outcomes = evaluate_entries(
            self._gates,
            entry_ids,
            context,
            registry=self._registry,
            conditions=self._conditions,
        )
        self._stage_outcomes.update((outcome.entry.id, outcome) for outcome in outcomes)
        return outcomes

    def carry_outcomes(
        self, outcomes: Iterable[GateOutcome]
    ) -> tuple[GateOutcome, ...]:
        """Hold outcomes another process evaluated at their stages.

        A build whose stages run as separate processes carries each earlier
        process's outcomes into the one that goes on: the US runtime reads
        them from the file each stage process saves
        (:meth:`~microcosm.build.us_runtime.gate_enforcement.USGateEnforcement.load_outcomes`).
        The run then holds each as it holds an outcome its own stage
        produced (:meth:`evaluate_entries`). It refuses to evaluate the entry
        again or to batch its phase. :meth:`record_phase` refuses a phase that
        marks the entry ``unreached`` or carries another outcome for it.
        Until its phase is recorded, the report carries the outcome in place
        of ``unreached``, so a later block in an earlier phase cannot record a
        gate another process measured as never reached; it counts toward
        ``shippable`` only once its phase is recorded.

        Every outcome is checked before any is held. Where the outcomes come
        from, such as a saved file's kind, scope and manifest digest, is the
        caller's to check.

        Returns:
            The outcomes, in the order given.

        Raises:
            ValueError: If the battery has blocked; an outcome does not
                resolve an entry this manifest declares, as it stands, or its
                entry binds to a phase outside the declared order; an entry
                is carried twice; the run already holds an outcome for an
                entry, evaluated here or carried in; an entry's phase is
                already recorded; an outcome is ``unreached``; or an
                ``applies_when`` entry's outcome disagrees with the run's
                conditions. A refused call holds none of the outcomes.
        """

        if self._blocked_at_phase is not None:
            raise ValueError(
                f"battery blocked at phase {self._blocked_at_phase!r}; no "
                "outcome may be carried in."
            )
        carried = tuple(outcomes)
        declared = {entry.id: entry for entry in self._gates.gates}
        for outcome in carried:
            entry = outcome.entry
            if declared.get(entry.id) != entry:
                raise ValueError(
                    f"the outcome for {entry.id!r} does not resolve an entry "
                    "this manifest declares, as it stands."
                )
            if entry.phase not in self._gates.phases:
                raise ValueError(
                    f"entry {entry.id!r} binds to phase {entry.phase!r}, which "
                    f"is not in the declared order {list(self._gates.phases)}."
                )
        ids = [outcome.entry.id for outcome in carried]
        repeated = sorted({entry_id for entry_id in ids if ids.count(entry_id) > 1})
        if repeated:
            raise ValueError(f"{repeated} are carried in more than once.")
        held = sorted(set(ids) & set(self._stage_outcomes))
        if held:
            raise ValueError(
                f"{held} already have an outcome on this run, evaluated here or "
                "carried in; each entry is evaluated once."
            )
        recorded = sorted(
            {
                outcome.entry.phase
                for outcome in carried
                if outcome.entry.phase in self._phase_reports
            }
        )
        if recorded:
            raise ValueError(
                f"outcomes of phase(s) {recorded}, which this run has already "
                "recorded, cannot be carried in."
            )
        unreached = sorted(
            outcome.entry.id
            for outcome in carried
            if outcome.status is GateStatus.UNREACHED
        )
        if unreached:
            raise ValueError(
                f"{unreached} are unreached; a process carries only the "
                "outcomes its stages produced, and only the assembly marks "
                "the entries a block left behind."
            )
        for outcome in carried:
            _check_conditional_outcome(
                outcome, _exemption(outcome.entry, self._conditions)
            )
        self._stage_outcomes.update((outcome.entry.id, outcome) for outcome in carried)
        return carried

    def record_phase(self, report: GatePhaseReport) -> None:
        """Persist an evaluated or verified cached phase before enforcement.

        This is the same ordered write-then-block boundary as ``run_phase``;
        it never reruns evaluators and never accepts a different gate policy.

        A phase assembled after an early block
        (:func:`assemble_phase_report` with ``blocked_by``) stopped part
        way: some of its entries were reached and the rest are
        ``unreached``. The entry its unreached entries name as the one that
        stopped it must block under this run's posture, and the run records
        ``blocked_at_phase`` in the same write, so the report on disk never
        shows a phase that stopped part way without its block, or names a
        blocker ``enforce`` would not block on. ``enforce`` then raises or
        marks as usual. A phase whose entries are all unreached, the record a
        graph keeps when an earlier phase blocked it, is recorded as before.

        Each entry this run holds a stage's outcome for, evaluated here
        (:meth:`evaluate_entries`) or carried in from another process
        (:meth:`carry_outcomes`), must reach the phase with that outcome: a
        phase that marks one ``unreached``, or carries another outcome for
        it, is refused, so a stage can neither drop a gate it evaluated nor
        keep a second evaluation in its place. Outcomes are compared by
        content (:func:`_same_outcome`), so the same outcome carried through a
        phase payload and back is accepted. The check covers only the entries
        whose stage outcome the run holds; for any other entry, such as one in
        a whole phase carried in from another process
        (:func:`gate_phase_report_from_payload`), the run has no outcome of
        its own to compare.

        Raises:
            ValueError: If the battery has blocked, the phase is out of
                order, its outcomes differ from the declared manifest, it
                marks unreached or carries another outcome for an entry whose
                stage outcome this run holds, or it stopped part way but names
                a blocker that does not block this run's posture, or nothing
                in it does.
        """
        if self._blocked_at_phase is not None:
            raise ValueError(f"battery blocked at phase {self._blocked_at_phase!r}.")
        if report.phase != self._next_phase():
            raise ValueError(
                f"phase {report.phase!r} is out of order; expected {self._next_phase()!r}."
            )
        gate_phase_report_payload(report, gates=self._gates)
        for outcome in report.outcomes:
            _check_conditional_outcome(
                outcome, _exemption(outcome.entry, self._conditions)
            )
        evaluated_unreached: list[str] = []
        replaced: list[str] = []
        for outcome in report.outcomes:
            produced = self._stage_outcomes.get(outcome.entry.id)
            if produced is None:
                continue
            if outcome.status is GateStatus.UNREACHED:
                evaluated_unreached.append(outcome.entry.id)
            elif not _same_outcome(outcome, produced):
                replaced.append(outcome.entry.id)
        if evaluated_unreached:
            raise ValueError(
                f"phase {report.phase!r} marks {sorted(evaluated_unreached)} "
                "unreached, but this run evaluated them at their stages, here "
                "or in a process whose outcomes it carries; record the "
                "outcomes those stages produced."
            )
        if replaced:
            raise ValueError(
                f"phase {report.phase!r} carries outcomes for {sorted(replaced)} "
                "other than the ones this run's stages produced; record the "
                "outcomes those stages produced."
            )
        statuses = {outcome.status for outcome in report.outcomes}
        stopped_early = GateStatus.UNREACHED in statuses and bool(
            statuses & _REACHED_STATUSES
        )
        if stopped_early:
            blocking = report.blocking_outcomes(
                release_candidate=self._release_candidate,
                synthetic_smoke=self._synthetic_smoke,
                waived=self._waivers,
                reduced_build=self._reduced_build,
            )
            if not blocking:
                raise ValueError(
                    f"phase {report.phase!r} stopped part way, but none of its "
                    "outcomes blocks this run's posture; a phase stops early "
                    "only on a block."
                )
            # The assembly names the blocker only in this reason; regenerate
            # it for each entry that does block, so a phase claiming another
            # blocker is refused rather than recorded.
            reasons = {
                _unreached_reason(outcome.entry.id, report.phase)
                for outcome in blocking
            }
            misnamed = sorted(
                outcome.entry.id
                for outcome in report.outcomes
                if outcome.status is GateStatus.UNREACHED
                and outcome.reason not in reasons
            )
            if misnamed:
                raise ValueError(
                    f"phase {report.phase!r} stopped part way, but its "
                    f"unreached entries {misnamed} do not name an entry that "
                    f"blocks this run's posture; blocking here: "
                    f"{sorted(outcome.entry.id for outcome in blocking)}."
                )
        self._phase_reports[report.phase] = report
        if stopped_early:
            self._blocked_at_phase = report.phase
        self._write_report()

    def enforce(self, phase: str, *, mode: BlockingMode) -> bool:
        """Apply the phase's blocking verdict, strictly after persistence.

        Returns:
            Whether the phase blocked. Under
            :attr:`BlockingMode.BLOCKS_ARTIFACT` a block raises instead —
            after the report, block included, is re-persisted.

        Raises:
            GateBatteryBlockedError: A blocking outcome under
                ``BLOCKS_ARTIFACT``.
            ValueError: If the phase has not run, or is not the most recent
                phase to have run.
        """

        evaluated = list(self._phase_reports)
        if not evaluated or evaluated[-1] != phase:
            raise ValueError(
                f"enforce({phase!r}) must follow run_phase({phase!r}); "
                f"evaluated so far: {evaluated}."
            )
        report = self._phase_reports[phase]
        blocking = report.blocking_outcomes(
            release_candidate=self._release_candidate,
            synthetic_smoke=self._synthetic_smoke,
            waived=self._waivers,
            reduced_build=self._reduced_build,
        )
        if not blocking:
            return False
        self._blocked_at_phase = phase
        self._write_report()
        if mode is BlockingMode.BLOCKS_ARTIFACT:
            failures = list(report.failures)
            for outcome in blocking:
                if outcome.status is GateStatus.EVIDENCE_ABSENT:
                    failures.append(f"[{outcome.entry.id}] {outcome.reason}")
            raise GateBatteryBlockedError(
                phase,
                failures,
                self._report_path,
                blocking_gate_ids=[outcome.entry.id for outcome in blocking],
            )
        return True

    # -- report assembly ----------------------------------------------------

    def _outcomes_by_entry(self) -> Iterator[GateOutcome]:
        evaluated: dict[str, GateOutcome] = {
            outcome.entry.id: outcome
            for report in self._phase_reports.values()
            for outcome in report.outcomes
        }
        for entry in self._gates.gates:
            outcome = evaluated.get(entry.id)
            if outcome is None:
                # No recorded phase holds the entry. If its stage ran, in this
                # run or in a process whose outcomes it carries, the report
                # carries that outcome, with its status: its phase may still
                # be recorded, or, after a block in an earlier phase, never.
                outcome = self._stage_outcomes.get(entry.id)
            exemption = _exemption(entry, self._conditions)
            if outcome is not None:
                yield outcome
            elif exemption is not None:
                # Declared non-applicability, and an exemption the run's
                # conditions give, are evaluation-independent: the entry would
                # not have run in any phase, reached or not.
                yield GateOutcome(
                    entry=entry,
                    status=GateStatus.NOT_APPLICABLE,
                    reason=exemption,
                )
            else:
                yield GateOutcome(entry=entry, status=GateStatus.UNREACHED)

    def _policy_sha256(self) -> str:
        return _canonical_sha256(
            [
                {
                    "id": entry.id,
                    "gate": entry.gate,
                    "phase": entry.phase,
                    "criticality": entry.criticality,
                    "parameters": _json_safe(dict(entry.parameters)),
                    "not_applicable": entry.not_applicable,
                    # Enforcement policy rides the policy hash when armed;
                    # the defaults stay out so unflagged entries keep their
                    # digest.
                    **_run_policy_payload(entry),
                }
                for entry in sorted(self._gates.gates, key=lambda e: e.id)
            ]
        )

    def report_payload(self) -> dict[str, object]:
        """The full schema-5 report with its attestation (schema 7).

        A reduced run's report and attestation also carry ``reduced_build``,
        and each entry the reduction lets through carries its
        ``reduced_build_record``, which the outcome digest covers. They are
        added here rather than in :meth:`_run_policy_record`, so a report of
        a run that is not reduced keeps its exact form.
        """

        outcomes = list(self._outcomes_by_entry())
        gates_payload = {outcome.entry.id: outcome.to_payload() for outcome in outcomes}
        for outcome in outcomes:
            record = reduced_build_record(outcome, reduced_build=self._reduced_build)
            if record is not None:
                gates_payload[outcome.entry.id]["reduced_build_record"] = record
        reduction: dict[str, object] = (
            {"reduced_build": self._reduced_build.to_payload()}
            if self._reduced_build is not None
            else {}
        )
        evidence_sha256 = {
            outcome.entry.id: outcome.evidence_sha256
            for outcome in outcomes
            if outcome.evidence_sha256 is not None
        }
        policy_sha256 = self._policy_sha256()
        recorded = set(self._phase_reports)
        blocking_ok = all(
            (
                outcome.status in _SHIPPABLE_STATUSES
                # A failure the gate measured on an entry the run waives
                # ships: the check file lets the run waive the entry, and the
                # report and its attestation record the waiver.
                or (outcome.entry.id in self._waivers and _measured_failure(outcome))
            )
            # A stage's outcome counts only once its phase is recorded; a
            # declared excuse, or one the run's conditions give, holds
            # whether or not its phase ran.
            and (
                outcome.entry.phase in recorded
                or _exemption(outcome.entry, self._conditions) is not None
            )
            for outcome in outcomes
            if outcome.entry.criticality == "release_blocking"
        )
        shippable = (
            self._release_candidate and self._blocked_at_phase is None and blocking_ok
        )
        attestation: dict[str, object] = {
            "schema_version": GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
            "producer": GATE_BATTERY_PRODUCER,
            "country": self._gates.country,
            "release_id": self._release_id,
            "release_candidate": self._release_candidate,
            "synthetic_smoke": self._synthetic_smoke,
            "spec_fingerprint": self._spec_fingerprint,
            "gates_manifest_sha256": self._gates_manifest_sha256,
            "policy_sha256": policy_sha256,
            "phases": list(self._gates.phases),
            "phases_evaluated": list(self._phase_reports),
            "blocked_at_phase": self._blocked_at_phase,
            "release_evidence": dict(self._release_evidence),
            "evidence_sha256": dict(evidence_sha256),
            "gate_outcomes_sha256": _canonical_sha256(gates_payload),
            **self._run_policy_record(),
            **reduction,
        }
        payload: dict[str, object] = {
            "schema_version": GATE_BATTERY_SCHEMA_VERSION,
            "country": self._gates.country,
            "release_id": self._release_id,
            "release_candidate": self._release_candidate,
            "synthetic_smoke": self._synthetic_smoke,
            "spec_fingerprint": self._spec_fingerprint,
            "gates_manifest_sha256": self._gates_manifest_sha256,
            "phases": list(self._gates.phases),
            "phases_evaluated": list(self._phase_reports),
            "blocked_at_phase": self._blocked_at_phase,
            "shippable": shippable,
            "gates": gates_payload,
            "policy_sha256": policy_sha256,
            "release_evidence": dict(self._release_evidence),
            "evidence_sha256": dict(evidence_sha256),
            **self._run_policy_record(),
            **reduction,
            "attestation": attestation,
        }
        return payload

    def _run_policy_record(self) -> dict[str, object]:
        """The run's conditions and waivers, as the report and its attestation
        carry them: each key only when its manifest uses conditions or a
        waiver is in force, so a report of a run with neither keeps the shape
        it had before they existed. A waiver of an entry that does not apply
        on the run was dropped when the run was made, so it is not recorded,
        and a run whose waivers were all dropped carries no ``waivers``."""

        uses_conditions = any(
            entry.applies_when is not None for entry in self._gates.gates
        )
        return {
            **({"conditions": dict(self._conditions)} if uses_conditions else {}),
            **(
                {
                    "waivers": {
                        entry_id: list(flags)
                        for entry_id, flags in self._waivers.items()
                    }
                }
                if self._waivers
                else {}
            ),
        }

    def _write_report(self) -> None:
        payload = self.report_payload()
        path = self._report_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)

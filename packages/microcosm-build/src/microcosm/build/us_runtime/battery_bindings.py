"""US gate bindings for the shared battery (microcosm#1585 item 11, PR 2 of 4).

Every US gate was written before the battery. It takes its evidence as
ordinary arguments, keeps its thresholds as module constants or keyword
defaults, and mints its own result name. A binding here adapts one such gate
to the battery's ``(context, parameters)`` call:

- the evidence comes from named context artifacts, and from the phase frame
  where the gate reads one;
- a threshold the gate already takes as a keyword is routed from the entry
  parameter of the same name, so the battery evaluates with the declared
  value;
- a threshold the gate reads from a module constant is *pinned*: the entry
  declares it, and the binding fails the entry closed unless the declared
  value equals today's constant. Once the national release decided through
  the battery (PR 3d), the constants no tool read in code any more were
  removed: their gates take those thresholds as required keywords, with no
  default, so the entry is their only source (:func:`us_declared_thresholds`
  gives them to a caller outside the battery). A constant that code still
  reads stays, pinned, until that code decides through the battery too;
- the gate's own result name is re-minted under the declared one, as
  :class:`~microcosm.build.gate_battery.EvaluatorBinding` does.

Most US gates are declared as ``stage_health`` entries whose ``check``
parameter names the gate, the UK's pattern for stage-time checks, so that no
name enters the shared vocabulary (``country_spec.ALLOWED_GATE_FUNCTIONS``)
before Max's Step 0 answer. One :class:`USCheckBinding` serves every such
entry, dispatching on ``check``.

A binding calls the gate function the gate's site calls, looked up where the
site looks it up and when it runs, so a test that patches a tool's global
reaches both verdicts. A reference is ``"tool:<name>"`` for a name in the
build tool's own module (the package never imports ``tools/``: the tool
passes its live ``globals()`` when it builds its registry, which works however
the tool was loaded), or ``"<module>:<name>"`` for a package module. Each registry call returns a new mapping and resolves every
reference once up front, so a misspelt name is refused before a gate runs and
no shared registry is mutated.
"""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

from microcosm.build.country_spec import GatesManifest, load_gates_manifest
from microcosm.build.gate_battery import (
    DEFAULT_REGISTRY,
    EvidenceContext,
    GateBatteryRun,
    GateBinding,
    part_manifest,
)
from microcosm.build.gates import GateResult

__all__ = [
    "us_part_digests",
    "us_part_manifest",
    "FRAME",
    "GATE_RETURN_VALUE",
    "GateReturnValue",
    "ToolNamespace",
    "USCheckBinding",
    "USGateSpec",
    "RETURNS",
    "declared_value",
    "resolve_reference",
    "us_check_binding",
    "us_declared_thresholds",
    "us_entry_thresholds",
]

#: The argument source that means "the phase's frame", not an artifact.
FRAME = "frame"

#: The artifact under which a site hands the battery a :class:`GateReturnValue`
#: to keep what its gate returned beside the verdict (a receipt, a surface, the
#: details the site writes), so the site needs no second evaluation.
GATE_RETURN_VALUE = "gate_return_value"


class GateReturnValue:
    """What one gate returned, kept for the site that evaluated it.

    ``returned`` stays False when the gate refused, raised or did not run.
    """

    def __init__(self) -> None:
        self.value: object = None
        self.returned = False


_TOOL = "tool"


def declared_value(value: object) -> object:
    """``value`` as a ``checks.json`` entry declares it (JSON's data model)."""

    if isinstance(value, Mapping):
        return {str(key): declared_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [declared_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(declared_value(item) for item in value)
    item = getattr(value, "item", None)
    if callable(item) and not isinstance(value, (bool, int, float, str)):
        return declared_value(item())
    return value


def _routed(value: object) -> object:
    """A declared value as the gate's keyword takes it: JSON lists as tuples.

    Gates format their bounds into failure lines, so a band must reach them
    as the tuple today's default is, or the two verdicts' lines would differ.
    """

    if isinstance(value, list):
        return tuple(_routed(item) for item in value)
    if isinstance(value, Mapping):
        return {key: _routed(item) for key, item in value.items()}
    return value


def _same(left: object, right: object) -> bool:
    return json.dumps(declared_value(left), sort_keys=True) == json.dumps(
        declared_value(right), sort_keys=True
    )


def _split_reference(reference: str) -> tuple[str, str]:
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        raise ValueError(
            f"reference {reference!r} must be 'tool:<name>' or '<module>:<name>'."
        )
    return module, name


#: A build tool's namespace: its module, or its live ``globals()``.
ToolNamespace = ModuleType | Mapping[str, Any]


def resolve_reference(reference: str, *, tool: ToolNamespace | None) -> object:
    """The object ``reference`` names, looked up now."""

    module, name = _split_reference(reference)
    if module == _TOOL:
        if tool is None:
            raise ValueError(
                f"{reference!r} names a tool global, but no tool was given."
            )
        if isinstance(tool, Mapping):
            try:
                return tool[name]
            except KeyError:
                raise AttributeError(f"the tool has no global {name!r}") from None
        return getattr(tool, name)
    return getattr(importlib.import_module(module), name)


@dataclass(frozen=True)
class USGateSpec:
    """How the battery calls one US gate.

    Attributes:
        check: The value of the entry's ``check`` parameter.
        legacy_name: The result name the gate mints today; re-minted under
            the declared gate name.
        gate: Reference to the gate function the site calls.
        positional: Argument sources passed positionally, in order: artifact
            keys, or :data:`FRAME`.
        arguments: Keyword argument to its source (artifact key or
            :data:`FRAME`).
        parameters: Threshold keywords the gate takes, each routed from the
            entry parameter of the same name.
        pinned: Entry parameter to the reference of the module constant the
            gate reads it from; the declared value must equal the constant.
        returns: How the gate hands back its verdict (:data:`RETURNS`):
            ``result``, a :class:`~microcosm.build.gates.GateResult` (or an
            object with ``passed`` and ``failures``); ``failures``, failure
            lines (none is a pass); ``failures_and_details``, a pair of those
            lines and a details mapping; ``result_and_details``, a pair whose
            first item is the result; ``failure_or_none``, one failure line or
            ``None``; ``mapping``, a dict carrying ``passed`` and
            ``failures``; or ``receipt``, a refusal-style check whose
            returning at all is a pass and whose ``refusals`` are its
            failures.
        refusals: Exception types a refusal-style check raises to fail; the
            binding reads one as a failure whose line is its message, as
            the shadow reads today's.
        flags: Routed parameter to the tool's argparse destination that
            also sets it per run. The entry declares the parser's default,
            and the battery grades the entry at the declared value.
        failure_lines: For a ``mapping`` gate, the reference of the function
            that gives the mapping's failure lines, passing or failing, as
            today's verdict reads them, for a gate whose own ``failures`` do
            not match its verdict. The district ESS gate fails a blocking
            collapse on its counts with no line, and passes a report-only
            entry it cannot evaluate with one.
    """

    check: str
    legacy_name: str
    gate: str
    positional: tuple[str, ...] = ()
    arguments: Mapping[str, str] = field(default_factory=dict)
    parameters: frozenset[str] = frozenset()
    pinned: Mapping[str, str] = field(default_factory=dict)
    returns: str = "result"
    refusals: tuple[type[BaseException], ...] = ()
    flags: Mapping[str, str] = field(default_factory=dict)
    failure_lines: str | None = None

    def __post_init__(self) -> None:
        if not self.check or not self.legacy_name:
            raise ValueError("a US gate spec needs its check and its legacy name.")
        _split_reference(self.gate)
        for reference in self.pinned.values():
            _split_reference(reference)
        keys = set(self.parameters) | set(self.pinned)
        if "check" in keys:
            raise ValueError(
                f"{self.check}: 'check' is the dispatch key, not a threshold."
            )
        if set(self.parameters) & set(self.pinned):
            raise ValueError(
                f"{self.check}: {sorted(set(self.parameters) & set(self.pinned))} "
                "are both routed and pinned."
            )
        overlap = keys & set(self.arguments)
        if overlap:
            raise ValueError(
                f"{self.check}: {sorted(overlap)} are both evidence and thresholds."
            )
        if self.returns not in RETURNS:
            raise ValueError(
                f"{self.check}: returns {self.returns!r} is not one of {sorted(RETURNS)}."
            )
        if self.returns == "receipt" and not self.refusals:
            raise ValueError(f"{self.check}: a receipt check fails only by a refusal.")
        if self.failure_lines is not None:
            if self.returns != "mapping":
                raise ValueError(
                    f"{self.check}: failure_lines reads a mapping; it returns "
                    f"{self.returns!r}."
                )
            _split_reference(self.failure_lines)
        stray_flags = sorted(set(self.flags) - set(self.parameters))
        if stray_flags:
            raise ValueError(
                f"{self.check}: flags {stray_flags} name parameters it does not route."
            )
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))
        object.__setattr__(self, "pinned", MappingProxyType(dict(self.pinned)))
        object.__setattr__(self, "flags", MappingProxyType(dict(self.flags)))

    @property
    def parameter_keys(self) -> frozenset[str]:
        return frozenset(self.parameters) | frozenset(self.pinned)

    @property
    def sources(self) -> tuple[str, ...]:
        return (*self.positional, *self.arguments.values())

    @property
    def artifact_keys(self) -> frozenset[str]:
        return frozenset(source for source in self.sources if source != FRAME)

    @property
    def needs_frame(self) -> bool:
        return FRAME in self.sources

    @property
    def callables(self) -> tuple[str, ...]:
        """The references the binding calls: the gate and its line maker."""

        return (self.gate,) + (
            (self.failure_lines,) if self.failure_lines is not None else ()
        )

    @property
    def references(self) -> tuple[str, ...]:
        return (*self.callables, *self.pinned.values())


def _as_gate_result(value: object, legacy_name: str) -> object:
    """A verdict object that is not a GateResult, read as today's code reads it.

    Today's sites read only ``passed``, ``failures`` and ``details``, and the
    builders' tests stand such objects in for gates; anything else is
    returned as is, and the executor fails it closed.
    """

    passed = getattr(value, "passed", None)
    failures = getattr(value, "failures", None)
    if not isinstance(passed, bool) or failures is None or isinstance(failures, str):
        return value
    return GateResult(
        name=str(getattr(value, "name", legacy_name)),
        passed=passed,
        failures=tuple(str(line) for line in failures),
        details=dict(getattr(value, "details", None) or {}),
    )


def _source(context: EvidenceContext, source: str) -> object:
    return context.frame if source == FRAME else context.artifacts[source]


class USCheckBinding:
    """One declared gate name serving many US gates, chosen by ``check``.

    Implements :class:`~microcosm.build.gate_battery.GateBinding`. Its
    ``parameter_keys`` is ``check`` plus every threshold any of its gates
    takes or pins, so ``validate_gate_parameters`` refuses an unknown key
    before a gate runs. An entry that declares fewer keys than its gate pins,
    or a key its own gate does not take, fails closed when it evaluates.

    Args:
        name: The declared gate name.
        specs: One per check.
        tool: The build tool's module, for ``"tool:"`` references.
    """

    def __init__(
        self,
        name: str,
        specs: Sequence[USGateSpec],
        *,
        tool: ToolNamespace | None = None,
    ) -> None:
        by_check: dict[str, USGateSpec] = {}
        for spec in specs:
            if spec.check in by_check:
                raise ValueError(f"{name}: check {spec.check!r} is declared twice.")
            by_check[spec.check] = spec
        unresolved = []
        for spec in by_check.values():
            for reference in spec.references:
                try:
                    target = resolve_reference(reference, tool=tool)
                except (AttributeError, ImportError, ValueError) as exc:
                    unresolved.append(f"{spec.check}: {reference} ({exc})")
                    continue
                if reference in spec.callables and not callable(target):
                    unresolved.append(f"{spec.check}: {reference} is not callable")
        if unresolved:
            raise ValueError(f"{name}: unresolved references: {unresolved}.")
        self.name = name
        self._tool = tool
        self._specs: Mapping[str, USGateSpec] = MappingProxyType(by_check)
        self.parameter_keys = frozenset(
            {"check"}.union(*(spec.parameter_keys for spec in specs))
        )

    @property
    def checks(self) -> Mapping[str, USGateSpec]:
        return self._specs

    @property
    def tool(self) -> ToolNamespace | None:
        return self._tool

    def _lookup(self, parameters: Mapping[str, Any]) -> USGateSpec | None:
        check = parameters.get("check")
        return self._specs.get(check) if isinstance(check, str) else None

    def _spec(self, parameters: Mapping[str, Any]) -> USGateSpec:
        spec = self._lookup(parameters)
        if spec is None:
            raise ValueError(
                f"{self.name}: no US gate is bound to check "
                f"{parameters.get('check')!r}; bound: {sorted(self._specs)}."
            )
        return spec

    def required_artifacts(self, parameters: Mapping[str, Any]) -> frozenset[str]:
        spec = self._lookup(parameters)
        return spec.artifact_keys if spec is not None else frozenset()

    def requires_frame(self, parameters: Mapping[str, Any]) -> bool:
        spec = self._lookup(parameters)
        return spec.needs_frame if spec is not None else False

    def pinned_values(self, check: str) -> dict[str, object]:
        """Today's value of each threshold ``check`` pins, as JSON data."""

        spec = self._specs[check]
        return {
            key: declared_value(resolve_reference(reference, tool=self._tool))
            for key, reference in spec.pinned.items()
        }

    def evaluate(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> GateResult:
        spec = self._spec(parameters)
        declared = {key: value for key, value in parameters.items() if key != "check"}
        unknown = sorted(set(declared) - spec.parameter_keys)
        if unknown:
            raise ValueError(
                f"check {spec.check!r} does not take parameter(s) {unknown}; it "
                f"takes {sorted(spec.parameter_keys)}."
            )
        undeclared = sorted(set(spec.pinned) - set(declared))
        if undeclared:
            raise ValueError(
                f"check {spec.check!r} pins {undeclared}, which the entry does "
                "not declare."
            )
        for key, reference in spec.pinned.items():
            today = resolve_reference(reference, tool=self._tool)
            if not _same(declared[key], today):
                raise ValueError(
                    f"check {spec.check!r}: declared {key}={declared_value(declared[key])!r} "
                    f"differs from today's {reference} = {declared_value(today)!r}; "
                    "until the flip the spec must equal today's constant."
                )
        gate = resolve_reference(spec.gate, tool=self._tool)
        try:
            value = gate(
                *(_source(context, source) for source in spec.positional),
                **{
                    argument: _source(context, source)
                    for argument, source in spec.arguments.items()
                },
                **{
                    key: _routed(declared[key])
                    for key in spec.parameters
                    if key in declared
                },
            )
        except spec.refusals as refusal:
            return GateResult(name=self.name, passed=False, failures=(str(refusal),))
        kept = context.artifacts.get(GATE_RETURN_VALUE)
        if isinstance(kept, GateReturnValue):
            kept.value, kept.returned = value, True
        value = _verdict_of(
            spec,
            value,
            failure_lines=(
                resolve_reference(spec.failure_lines, tool=self._tool)
                if spec.failure_lines is not None
                else None
            ),
        )
        if isinstance(value, GateResult) and value.name == spec.legacy_name:
            value = replace(value, name=self.name)
        return value

    def evidence_payload(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> object | None:
        return None


#: How a gate hands back its verdict (:attr:`USGateSpec.returns`).
RETURNS = frozenset(
    {
        "result",
        "failures",
        "failures_and_details",
        "result_and_details",
        "failure_or_none",
        "mapping",
        "receipt",
    }
)


def _lines(value: object, check: str) -> tuple[str, ...]:
    if isinstance(value, str):
        raise TypeError(f"check {check!r} returned one string, not lines.")
    return tuple(str(line) for line in value)


def _verdict_of(
    spec: USGateSpec,
    value: Any,
    *,
    failure_lines: Callable[[Mapping[str, Any]], Sequence[str]] | None = None,
) -> object:
    """The gate's return value as its result, by :attr:`USGateSpec.returns`.

    ``failure_lines`` is the resolved :attr:`USGateSpec.failure_lines`: a
    mapping's lines come from it whether it passes or fails, since a result
    that fails must name why and one that passes must name nothing.
    """

    name = spec.legacy_name
    if spec.returns == "result":
        return value if isinstance(value, GateResult) else _as_gate_result(value, name)
    if spec.returns == "result_and_details":
        first = value[0]
        return first if isinstance(first, GateResult) else _as_gate_result(first, name)
    if spec.returns == "receipt":
        return GateResult(name=name, passed=True)
    if spec.returns == "mapping":
        passed = bool(value.get("passed"))
        failures = _lines(
            failure_lines(value)
            if failure_lines is not None
            else value.get("failures") or (),
            spec.check,
        )
        details = {key: item for key, item in value.items() if key != "failures"}
        return GateResult(
            name=name,
            passed=passed,
            failures=failures,
            details=details,
        )
    if spec.returns == "failure_or_none":
        if value is None:
            return GateResult(name=name, passed=True)
        return GateResult(name=name, passed=False, failures=(str(value),))
    details: dict[str, object] = {}
    if spec.returns == "failures_and_details":
        value, raw_details = value
        details = dict(raw_details or {})
    failures = _lines(value, spec.check)
    return GateResult(
        name=name, passed=not failures, failures=failures, details=details
    )


def us_entry_thresholds(gates: Any, entry_id: str) -> dict[str, object]:
    """The thresholds one entry of ``gates`` declares, as its gate takes them.

    A stage that records a threshold its entry's gate grades against (a
    receipt's share band, say) reads it here when the check file is the
    threshold's only source, so the receipt holds the value the battery
    hands the gate.
    """

    entries = [entry for entry in gates.gates if entry.id == entry_id]
    if len(entries) != 1:
        raise ValueError(
            f"the check file declares {len(entries)} entries {entry_id!r}; "
            "expected one."
        )
    return {
        key: _routed(value)
        for key, value in entries[0].parameters.items()
        if key != "check"
    }


def us_check_binding(
    name: str,
    specs: Sequence[USGateSpec],
    *,
    tool: ToolNamespace | None = None,
    extra: Mapping[str, GateBinding] | None = None,
) -> dict[str, GateBinding]:
    """A fresh registry: the shared bindings, ``extra``, and ``name`` over ``specs``."""

    return {
        **DEFAULT_REGISTRY,
        **dict(extra or {}),
        name: USCheckBinding(name, specs, tool=tool),
    }


# ---------------------------------------------------------------------------
# The four parts' gates
# ---------------------------------------------------------------------------

_US = "microcosm.build.us_runtime"


def _pins(module: str, *constants: str) -> dict[str, str]:
    """Pinned parameters named after today's constants.

    ``_RENT_SHARE_BAND`` in ``us_runtime.housing_inputs`` is declared as
    ``rent_share_band``.
    """

    return {
        constant.lstrip("_").lower(): f"{_US}.{module}:{constant}"
        for constant in constants
    }


def _frame_check(
    check: str,
    legacy_name: str,
    gate: str,
    module: str,
    *thresholds: str,
) -> USGateSpec:
    """A signal gate over the stage frame, called as the tool calls it.

    A threshold named in lower case is a keyword the gate takes, routed from
    the entry parameter of that name; one named as a module constant is
    pinned to it.
    """

    return USGateSpec(
        check=check,
        legacy_name=legacy_name,
        gate=f"tool:{gate}",
        positional=(FRAME,),
        parameters=frozenset(name for name in thresholds if name.islower()),
        pinned=_pins(module, *(name for name in thresholds if not name.islower())),
    )


#: The frame signal gates both the base builder and the national release
#: run, keyed by check: (legacy name, gate function, module, thresholds: the
#: keywords it takes, and the module constants it still reads). Each tool
#: calls its own global of the same name.
_SHARED_FRAME_SIGNALS: Mapping[str, tuple[str, str, str, tuple[str, ...]]] = (
    MappingProxyType(
        {
            "relationship_inputs_signal": (
                "relationship_inputs_signal",
                "us_relationship_inputs_signal_gate",
                "relationship_inputs",
                (
                    "household_head_share_band",
                    "separated_share_band",
                    "surviving_spouse_share_band",
                    "unmarried_partner_share_band",
                ),
            ),
            "spm_independence_role_signal": (
                "spm_independence_role_signal",
                "us_spm_independence_role_signal_gate",
                "spm_independence_role",
                ("role_share_band", "minor_role_share_band"),
            ),
            "medicare_take_up_input_signal": (
                "medicare_take_up_input_signal",
                "us_medicare_take_up_signal_gate",
                "medicare_take_up",
                ("weighted_enrolled_share_band", "channel_enrolled_share_band"),
            ),
            "housing_inputs_signal": (
                "housing_inputs_signal",
                "us_housing_inputs_signal_gate",
                "housing_inputs",
                ("_RENT_SHARE_BAND", "_HOUSING_ASSISTANCE_SHARE_BAND"),
            ),
            "eligibility_inputs_signal": (
                "eligibility_inputs_signal",
                "us_eligibility_inputs_signal_gate",
                "eligibility_inputs",
                (
                    "disabled_share_band",
                    "full_time_student_share_band",
                    "parent_share_band",
                    "veterans_benefits_share_band",
                ),
            ),
            "pregnancy_signal": (
                "pregnancy_signal",
                "us_pregnancy_signal_gate",
                "pregnancy",
                ("pregnant_share_band",),
            ),
            "wic_claim_input_signal": (
                "wic_claim_input_signal",
                "us_wic_claim_signal_gate",
                "wic_claim",
                ("_WEIGHTED_CLAIM_SHARE_BAND", "_CATEGORY_WEIGHTED_CLAIM_SHARE_BANDS"),
            ),
            "esi_premiums_signal": (
                "esi_premiums_signal",
                "us_esi_premiums_signal_gate",
                "esi_premiums",
                ("_POSITIVE_SHARE_BAND", "_RAW_MEAN_BAND"),
            ),
            "prior_year_income_signal": (
                "prior_year_income_signal",
                "us_prior_year_income_signal_gate",
                "prior_year_income",
                (
                    "previous_year_available_share_band",
                    "self_employment_nonzero_share_band",
                ),
            ),
            "prior_year_income_source_reconciliation": (
                "prior_year_income_source_reconciliation",
                "us_prior_year_income_source_reconciliation_gate",
                "prior_year_income",
                (),
            ),
            "qbi_inputs_signal": (
                "qbi_inputs_signal",
                "us_qbi_inputs_signal_gate",
                "qbi_inputs",
                (
                    "boolean_share_bands",
                    "numeric_nonzero_share_bands",
                    "invariant_atol",
                ),
            ),
            "farm_business_income_signal": (
                "farm_business_income_signal",
                "us_farm_business_income_signal_gate",
                "farm_business_income",
                ("nonzero_share_bands",),
            ),
            "domestic_production_ald_signal": (
                "domestic_production_ald_signal",
                "us_domestic_production_ald_signal_gate",
                "domestic_production",
                ("domestic_production_ald_positive_share_band",),
            ),
            "child_support_inputs_signal": (
                "child_support_inputs_signal",
                "us_child_support_signal_gate",
                "child_support",
                ("_NONZERO_SHARE_BANDS", "_CHANNEL_NONZERO_SHARE_BAND"),
            ),
            "disability_benefits_signal": (
                "disability_benefits_signal",
                "us_disability_benefits_signal_gate",
                "disability_benefits",
                ("_NONZERO_SHARE_BAND", "_CHANNEL_NONZERO_SHARE_BANDS"),
            ),
            "workers_compensation_signal": (
                "workers_compensation_signal",
                "us_workers_compensation_signal_gate",
                "workers_compensation",
                ("_NONZERO_SHARE_BAND", "_CHANNEL_NONZERO_SHARE_BANDS"),
            ),
            "weeks_unemployed_signal": (
                "weeks_unemployed_signal",
                "us_weeks_unemployed_signal_gate",
                "weeks_unemployed",
                (
                    "channel_positive_share_bands",
                    "channel_weighted_mean_weeks_bands",
                ),
            ),
            "educator_expense_signal": (
                "educator_expense_signal",
                "us_educator_expense_signal_gate",
                "educator_expenses",
                ("overall_positive_share_band", "puf_positive_share_band"),
            ),
            "form_4952_election_signal": (
                "form_4952_election_signal",
                "us_form_4952_election_signal_gate",
                "form_4952",
                ("overall_positive_share_band", "puf_positive_share_band"),
            ),
            "salt_refund_income_signal": (
                "salt_refund_income_signal",
                "us_salt_refund_income_signal_gate",
                "salt_refund_income",
                ("overall_positive_share_band", "puf_positive_share_band"),
            ),
            "capital_gain_details_signal": (
                "capital_gain_details_signal",
                "us_capital_gain_details_signal_gate",
                "capital_gain_details",
                ("signal_bands",),
            ),
            "childcare_inputs_signal": (
                "childcare_inputs_signal",
                "us_childcare_signal_gate",
                "childcare",
                ("_NONZERO_SHARE_BAND",),
            ),
            "adult_care_inputs_signal": (
                "adult_care_inputs_signal",
                "us_adult_care_signal_gate",
                "adult_care",
                ("_FLAG_SHARE_BAND", "_EXPENSE_PLAUSIBILITY_CEILING"),
            ),
            "energy_subsidy_signal": (
                "energy_subsidy_signal",
                "us_energy_subsidy_signal_gate",
                "energy_subsidy",
                ("_OVERALL_POSITIVE_SHARE_BAND", "_CHANNEL_POSITIVE_SHARE_BANDS"),
            ),
            "alimony_inputs_signal": (
                "alimony_inputs_signal",
                "us_alimony_signal_gate",
                "alimony",
                ("nonzero_share_band",),
            ),
            "casualty_loss_signal": (
                "casualty_loss_signal",
                "us_casualty_loss_signal_gate",
                "casualty_losses",
                ("casualty_loss_nonzero_share_band",),
            ),
            "misc_itemized_signal": (
                "misc_itemized_signal",
                "us_misc_itemized_signal_gate",
                "misc_itemized",
                ("misc_itemized_nonzero_share_band",),
            ),
            "retirement_contributions_signal": (
                "retirement_contributions_signal",
                "us_retirement_contributions_signal_gate",
                "retirement_contributions",
                ("_NONZERO_SHARE_BAND",),
            ),
            "retirement_distributions_signal": (
                "retirement_distributions_signal",
                "us_retirement_distributions_signal_gate",
                "retirement_distributions",
                ("nonzero_share_bands",),
            ),
            "education_inputs_signal": (
                "education_inputs_signal",
                "us_education_inputs_signal_gate",
                "education_inputs",
                ("_TUITION_SHARE_BAND", "_ASSISTANCE_SHARE_BAND"),
            ),
        }
    )
)


def _shared_frame_checks(*checks: str) -> tuple[USGateSpec, ...]:
    return tuple(
        _frame_check(check, legacy, gate, module, *constants)
        for check in checks
        for legacy, gate, module, constants in (_SHARED_FRAME_SIGNALS[check],)
    )


#: Thresholds the geography ladder gate takes as keywords today.
_GEOGRAPHY_LADDER_THRESHOLDS = frozenset(
    {
        "nyc_share_bounds",
        "nyc_share_of_new_york_bounds",
        "place_share_bounds",
        "cbsa_share_bounds",
        "sld_min_share",
    }
)


def _us_base_specs() -> tuple[USGateSpec, ...]:
    return (
        *_shared_frame_checks(
            "relationship_inputs_signal",
            "spm_independence_role_signal",
            "medicare_take_up_input_signal",
            "housing_inputs_signal",
            "eligibility_inputs_signal",
            "pregnancy_signal",
            "wic_claim_input_signal",
            "esi_premiums_signal",
            "prior_year_income_signal",
            "prior_year_income_source_reconciliation",
            "qbi_inputs_signal",
            "farm_business_income_signal",
            "domestic_production_ald_signal",
            "child_support_inputs_signal",
            "disability_benefits_signal",
            "workers_compensation_signal",
            "weeks_unemployed_signal",
            "educator_expense_signal",
            "form_4952_election_signal",
            "salt_refund_income_signal",
            "capital_gain_details_signal",
            "childcare_inputs_signal",
            "adult_care_inputs_signal",
            "energy_subsidy_signal",
            "alimony_inputs_signal",
            "casualty_loss_signal",
            "misc_itemized_signal",
            "retirement_contributions_signal",
            "retirement_distributions_signal",
            "education_inputs_signal",
        ),
        USGateSpec(
            check="geography_ladder",
            legacy_name="us_geography_ladder",
            gate="tool:us_geography_ladder_gate",
            positional=("household", "household_weights"),
            parameters=_GEOGRAPHY_LADDER_THRESHOLDS,
        ),
        USGateSpec(
            check="block_location",
            legacy_name="us_block_location",
            gate="tool:us_block_location_gate",
            positional=("household", "location_ladder"),
        ),
    )


#: Configuration and thresholds the PUMA ladder gate takes as keywords today.
_PUMA_LADDER_KEYWORDS = frozenset(
    {"assign_tract", "nyc_share_bounds", "nyc_share_of_new_york_bounds"}
)

#: The pool and the national release call the same gate for their own period.
_IMMIGRATION_COMPOSITION = USGateSpec(
    check="immigration_composition",
    legacy_name="immigration_composition",
    gate="tool:us_immigration_composition_gate",
    positional=(FRAME,),
    arguments={"time_period": "time_period"},
    pinned=_pins(
        "immigration",
        "_NON_CITIZEN_SHARE_BAND",
        "_UNDOCUMENTED_ANCHOR_RELATIVE_BAND",
        "_HUMANITARIAN_TARGET_RELATIVE_BAND",
    ),
)


def _us_pool_specs() -> tuple[USGateSpec, ...]:
    return (
        USGateSpec(
            check="puma_ladder",
            legacy_name="us_puma_ladder",
            gate="tool:us_puma_ladder_gate",
            positional=("household", "household_weights"),
            parameters=_PUMA_LADDER_KEYWORDS,
        ),
        USGateSpec(
            check="block_location",
            legacy_name="us_block_location",
            gate="tool:us_block_location_gate",
            positional=("household", "location_ladder"),
        ),
        USGateSpec(
            # Evaluated inside the pool runtime's source preparation, not in
            # the tool, so the binding calls the runtime's own global.
            check="hours_worked_signal",
            legacy_name="hours_worked_signal",
            gate=f"{_US}.multispine_pool:us_hours_worked_signal_gate",
            positional=(FRAME,),
            pinned=_pins(
                "hours_worked", "_WORKED_SHARE_BAND", "_MEAN_WEEKLY_HOURS_BAND"
            ),
        ),
        USGateSpec(
            check="stacked_completeness",
            legacy_name="us_stacked_completeness",
            gate="tool:stacked_completeness_gate",
            positional=(FRAME,),
            arguments={"tail_manifest": "tail_manifest"},
        ),
        USGateSpec(
            check="by_origin_battery",
            legacy_name="us_by_origin_battery",
            gate="tool:by_origin_battery",
            positional=(FRAME,),
            arguments={"tail_manifest": "tail_manifest"},
            pinned=_pins(
                "stacked_spine",
                "_BATTERY_INCIDENCE_RATIO_BOUNDS",
                "_BATTERY_QUANTILES",
                "_BATTERY_QUANTILE_ENVELOPE_TOLERANCE",
                "_BATTERY_CATEGORICAL_TVD_TOLERANCE",
                "_MASS_RTOL",
            ),
        ),
        _IMMIGRATION_COMPOSITION,
    )


def _tool_pins(*constants: str) -> dict[str, str]:
    """Pinned parameters named after the tool's own module constants."""

    return {constant.lstrip("_").lower(): f"tool:{constant}" for constant in constants}


#: Frame signal gates only the national release runs: (check, legacy name,
#: gate, module, thresholds as :data:`_SHARED_FRAME_SIGNALS` gives them).
_NATIONAL_FRAME_SIGNALS: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    (
        "take_up_signal",
        "take_up_signal",
        "us_take_up_signal_gate",
        "take_up",
        ("US_TAKE_UP_SHARE_BAND",),
    ),
    (
        "hours_worked_signal",
        "hours_worked_signal",
        "us_hours_worked_signal_gate",
        "hours_worked",
        ("_WORKED_SHARE_BAND", "_MEAN_WEEKLY_HOURS_BAND"),
    ),
    (
        "snap_take_up_signal",
        "snap_take_up_signal",
        "us_snap_take_up_signal_gate",
        "snap_take_up",
        ("_TAKE_UP_SHARE_BAND",),
    ),
    (
        "snap_discretionary_exemption_signal",
        "snap_discretionary_exemption_signal",
        "us_snap_discretionary_exemption_signal_gate",
        "snap_discretionary_exemption",
        ("exempt_share_band",),
    ),
    (
        "ssi_disability_criteria_signal",
        "ssi_disability_criteria_signal",
        "us_ssi_disability_criteria_signal_gate",
        "ssi_disability_criteria",
        ("true_share_band",),
    ),
    (
        "sipp_head_start_signal",
        "sipp_head_start_signal",
        "us_sipp_head_start_signal_gate",
        "sipp_head_start",
        ("_ELIGIBLE_TAKE_UP_SHARE_BAND",),
    ),
    (
        "scf_auto_loans_signal",
        "scf_auto_loans_signal",
        "us_scf_auto_loans_signal_gate",
        "scf_auto_loans",
        ("_AUTO_LOAN_NONZERO_SHARE_BAND",),
    ),
    (
        "scf_education_debt_signal",
        "scf_education_debt_signal",
        "us_scf_education_debt_signal_gate",
        "scf_education_debt",
        ("borrower_household_share_band",),
    ),
    (
        "cps_educational_attainment_signal",
        "cps_educational_attainment_signal",
        "us_cps_educational_attainment_signal_gate",
        "educational_attainment",
        ("less_than_high_school_share_band", "bachelors_or_higher_share_band"),
    ),
    (
        "sipp_vehicles_signal",
        "sipp_vehicles_signal",
        "us_sipp_vehicles_signal_gate",
        "sipp_vehicles",
        ("_OWNED_NONZERO_SHARE_BAND", "value_nonzero_share_band"),
    ),
    (
        "voluntary_filing_signal",
        "voluntary_filing_signal",
        "us_voluntary_filing_signal_gate",
        "voluntary_filing",
        ("true_share_band",),
    ),
    (
        "sipp_tips_signal",
        "sipp_tips_signal",
        "us_sipp_tips_signal_gate",
        "sipp_tips",
        ("_TIPPED_OCCUPATION_SHARE_BAND", "_TIP_INCOME_NONZERO_SHARE_BAND"),
    ),
    (
        "org_wages_signal",
        "org_wages_signal",
        "us_org_wages_signal_gate",
        "org_wages",
        ("_SHARE_BANDS",),
    ),
    (
        "other_health_insurance_premiums_signal",
        "other_health_insurance_premiums_signal",
        "us_other_health_insurance_signal_gate",
        "other_health_insurance",
        ("_POSITIVE_SHARE_BAND",),
    ),
)


def _us_national_specs() -> tuple[USGateSpec, ...]:
    return (
        # Preflight: the registers and the target surface, before any stage.
        USGateSpec(
            check="validation_input_coverage",
            legacy_name="us_validation_input_coverage",
            gate="tool:us_validation_input_coverage_gate",
        ),
        USGateSpec(
            check="register_consistency",
            legacy_name="us_register_consistency",
            gate="tool:us_register_consistency_gate",
            arguments={
                "degenerate_reviewed_exclusions": "degenerate_reviewed_exclusions",
                "documented_absent_inputs": "documented_absent_inputs",
                "nonconstant_required_columns": "nonconstant_required_columns",
            },
        ),
        USGateSpec(
            check="esi_anchor_feed",
            legacy_name="esi_anchor_feed",
            gate="tool:us_esi_premiums_anchor_feed_mismatches",
            positional=("ledger_facts",),
            returns="failures",
        ),
        USGateSpec(
            check="target_parity",
            legacy_name="us_release_target_parity",
            gate="tool:us_release_target_parity_gate",
            positional=("target_parity_registry",),
        ),
        USGateSpec(
            check="target_profile_coverage",
            legacy_name="target_profile_coverage",
            gate="tool:target_profile_coverage_gate",
            positional=("target_specs", "target_coverage_requirements"),
        ),
        # The staged stages' signal gates.
        USGateSpec(
            check="capital_gains_tail_survives_selection",
            legacy_name="capital_gains_tail_survives_selection",
            gate="tool:assert_puf_capital_gains_tail_survives_selection",
            positional=("tail_candidate_frame", FRAME),
            arguments={"require_present": "tail_require_present"},
            refusals=(ValueError,),
            returns="receipt",
        ),
        *_shared_frame_checks(
            "weeks_unemployed_signal",
            "qbi_inputs_signal",
            "farm_business_income_signal",
            "domestic_production_ald_signal",
            "child_support_inputs_signal",
            "disability_benefits_signal",
            "workers_compensation_signal",
            "educator_expense_signal",
            "form_4952_election_signal",
            "salt_refund_income_signal",
            "capital_gain_details_signal",
            "childcare_inputs_signal",
            "energy_subsidy_signal",
            "alimony_inputs_signal",
            "casualty_loss_signal",
            "misc_itemized_signal",
            "retirement_contributions_signal",
            "relationship_inputs_signal",
            "spm_independence_role_signal",
            "medicare_take_up_input_signal",
            "prior_year_income_signal",
            "housing_inputs_signal",
            "retirement_distributions_signal",
            "eligibility_inputs_signal",
            "education_inputs_signal",
            "pregnancy_signal",
            "wic_claim_input_signal",
            "esi_premiums_signal",
        ),
        _IMMIGRATION_COMPOSITION,
        *(
            _frame_check(check, legacy, gate, module, *constants)
            for check, legacy, gate, module, constants in _NATIONAL_FRAME_SIGNALS
        ),
        USGateSpec(
            check="base_population_scale",
            legacy_name="base_population_scale",
            gate="tool:_base_population_scale_gate",
            positional=(FRAME,),
            arguments={"mass_repair": "base_population_mass_repair"},
            pinned=_tool_pins("US_BASE_PERSON_POPULATION_MAX_ABS_RELATIVE_ERROR"),
        ),
        USGateSpec(
            check="reported_coverage_vintage_signal",
            legacy_name="reported_coverage_vintage_signal",
            gate="tool:us_reported_coverage_vintage_signal_gate",
            positional=(FRAME,),
            parameters=frozenset({"us_reported_coverage_vintage_gate_min_rows"}),
        ),
        USGateSpec(
            check="scf_wealth_signal",
            legacy_name="scf_wealth_signal",
            gate="tool:us_scf_wealth_signal_gate",
            positional=(FRAME,),
            arguments={"require_sipp_blend": "scf_require_sipp_blend"},
            parameters=frozenset(
                {
                    "bank_nonzero_share_band",
                    "stock_nonzero_share_band",
                    "bond_nonzero_share_band",
                    "net_worth_nonzero_share_band",
                    "net_worth_positive_share_band",
                    "net_worth_negative_share_band",
                    "scf_source_share_band",
                }
            ),
            pinned=_pins("scf_wealth", "_BANK_LOW_TAIL_THRESHOLD"),
        ),
        USGateSpec(
            check="ssi_take_up",
            legacy_name="ssi_take_up",
            gate="tool:us_ssi_take_up_gate",
            positional=("ssi_take_up_diagnostics",),
            arguments={"targets": "ssi_band_targets"},
            # The slack on each band's documented prior.
            pinned=_pins("ssi_take_up", "_PRIOR_EPSILON"),
        ),
        USGateSpec(
            check="health_input_signal",
            legacy_name="health_input_signal",
            gate="tool:_health_input_signal_gate",
            positional=(FRAME,),
        ),
        USGateSpec(
            check="medicaid_take_up",
            legacy_name="medicaid_take_up",
            gate="tool:us_medicaid_take_up_gate",
            positional=("medicaid_take_up_diagnostics",),
            parameters=frozenset({"tolerance"}),
        ),
        USGateSpec(
            check="snap_state_take_up",
            legacy_name="snap_state_take_up",
            gate="tool:us_snap_state_take_up_gate",
            positional=("snap_state_take_up_diagnostics",),
            parameters=frozenset({"tolerance"}),
        ),
        USGateSpec(
            check="degenerate_input_signal",
            legacy_name="degenerate_input_signal",
            gate="tool:_degenerate_input_signal_gate",
            positional=(FRAME, "policyengine_engine"),
        ),
        USGateSpec(
            check="ecps_parity",
            legacy_name="parity",
            gate="tool:_ecps_parity_gate",
            positional=(FRAME,),
        ),
        # After the solve: the terminal batch and the export checks.
        USGateSpec(
            check="exact_k_puf_capital_gains_tail",
            legacy_name="exact_k_puf_capital_gains_tail",
            gate="tool:_exact_k_puf_tail_support_gate",
            positional=(FRAME, "exact_k_support"),
        ),
        USGateSpec(
            check="ssi_take_up_delivery",
            legacy_name="ssi_take_up_delivery",
            gate="tool:us_ssi_take_up_delivery_gate",
            positional=("ssi_take_up_diagnostics",),
            arguments={
                "targets": "ssi_band_targets",
                "enforcement_fences": "ssi_enforcement_fences",
            },
            pinned=_pins(
                "ssi_take_up", "US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE"
            ),
        ),
        USGateSpec(
            check="exact_k_frozen_register_fit",
            legacy_name="exact_k_frozen_register_fit",
            gate="tool:_exact_k_frozen_register_fit_gate",
            positional=("calibration_result", "incumbent_diagnostics"),
            arguments={
                "target_registry": "target_registry",
                "target_loss_weights": "target_loss_weights",
                "configured_loss_basis": "configured_loss_basis",
                "incumbent_loss_basis": "incumbent_loss_basis",
            },
            pinned=_tool_pins("US_FISCAL_TARGET_LOSS_CAP"),
        ),
        USGateSpec(
            check="release_gate_failures",
            legacy_name="release_gate_failures",
            gate="tool:_release_gate_failures",
            positional=("calibration_result", "target_compilation"),
            arguments={
                name: f"release_gates_{name}"
                for name in (
                    "target_profile_gate",
                    "health_input_gate",
                    "base_population_gate",
                    "immigration_gate",
                    "degenerate_input_gate",
                    "ecps_parity_gate",
                    "hours_worked_gate",
                    "snap_take_up_gate",
                    "eligibility_inputs_gate",
                    "pregnancy_gate",
                    "reported_coverage_vintage_gate",
                    "snap_discretionary_exemption_gate",
                )
            },
            returns="failures",
        ),
        USGateSpec(
            check="release_zero_support_targets",
            legacy_name="release_zero_support_targets",
            gate="tool:_release_zero_support_target_failures",
            positional=("calibration_result", "target_compilation"),
            arguments={"target_registry": "release_gates_target_registry"},
            returns="failures",
        ),
        USGateSpec(
            check="release_critical_target_fit",
            legacy_name="release_critical_target_fit",
            gate="tool:_release_critical_target_fit_failures",
            positional=("calibration_result",),
            arguments={
                "incumbent_diagnostics": "release_gates_incumbent_diagnostics",
                "target_registry": "release_gates_target_registry",
            },
            # The cap on a critical target that improves on the incumbent. Each
            # target's own tolerance sits in the critical-target register.
            pinned=_tool_pins("US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR"),
            returns="failures",
        ),
        USGateSpec(
            check="release_soi_table_1_4_national_dollar_fit",
            legacy_name="release_soi_table_1_4_national_dollar_fit",
            gate="tool:_release_soi_table_1_4_national_dollar_fit_failures",
            positional=("calibration_result",),
            arguments={"target_registry": "release_gates_target_registry"},
            returns="failures",
        ),
        USGateSpec(
            check="spm_composition",
            legacy_name="spm_composition",
            gate="tool:_spm_composition_gate_failures",
            positional=(FRAME,),
            arguments={"stage": "spm_composition_stage"},
            returns="failures_and_details",
        ),
        USGateSpec(
            check="stored_inputs",
            legacy_name="stored_inputs",
            gate="tool:_stored_input_gate_failures",
            positional=(FRAME,),
            arguments={"stage": "stored_inputs_stage"},
            returns="failures_and_details",
        ),
        USGateSpec(
            check="release_input_coverage",
            legacy_name="us_release_input_coverage",
            gate="tool:us_release_input_coverage_gate",
            positional=(FRAME, "release_engine"),
        ),
        USGateSpec(
            check="esi_premiums_anchor",
            legacy_name="esi_premiums_anchor",
            gate="tool:us_esi_premiums_anchor_gate",
            positional=(FRAME,),
            arguments={"time_period": "time_period"},
            pinned=_pins(
                "esi_premiums",
                "ANCHOR_RELATIVE_TOLERANCE",
                "_EMPLOYED_SHARE_BAND",
                "_RAW_MEAN_BAND",
            ),
        ),
        USGateSpec(
            # The export frame at the release weights, the calibrated target
            # surface (for the PEP age-0 target) and the base frame, whose
            # weights give the starting ESS (microcosm#1888).
            check="infant_support_signal",
            legacy_name="infant_support_signal",
            gate="tool:us_infant_support_signal_gate",
            positional=(FRAME,),
            arguments={
                "target_registry": "target_registry",
                "starting_frame": "base_frame",
                "period": "period",
            },
            parameters=frozenset({"age_0_target_relative_tolerance"}),
        ),
        USGateSpec(
            # The current build of the national line, on the shared rule
            # (microcosm#2088): every value is pinned, so the declared values
            # and the values the gate reads move together.
            check="export_input_mass_parity",
            legacy_name="input_mass_parity",
            gate="tool:_export_input_mass_gate",
            positional=(FRAME, "export_input_mass_reference"),
            arguments={
                "reviewed_exclusions": "export_input_mass_reviewed_exclusions",
            },
            pinned={
                parameter: f"{_US}.input_mass_reference:{constant}"
                for parameter, constant in (
                    ("reference", "US_INPUT_MASS_REFERENCE_NAME"),
                    (
                        "reference_registry",
                        "US_INPUT_MASS_REFERENCE_REGISTRY_DECLARATION",
                    ),
                    ("relative_tolerance", "US_EXPORT_INPUT_MASS_RELATIVE_TOLERANCE"),
                    (
                        "minimum_reference_total",
                        "US_EXPORT_INPUT_MASS_MINIMUM_REFERENCE_TOTAL",
                    ),
                    (
                        "maximum_relative_drop",
                        "US_EXPORT_INPUT_MASS_MAXIMUM_RELATIVE_DROP",
                    ),
                    (
                        "reviewed_exclusions_resource",
                        "US_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE",
                    ),
                    ("structural_columns", "US_INPUT_MASS_STRUCTURAL_COLUMNS"),
                    ("comparison_terms", "US_INPUT_MASS_TERMS_DECLARATION"),
                )
            },
        ),
        USGateSpec(
            check="qrf_tail_concentration",
            legacy_name="tail_concentration",
            gate="tool:_qrf_tail_concentration_gate",
            positional=(FRAME,),
            arguments={"reviewed_exclusions": "qrf_tail_reviewed_exclusions"},
            returns="result_and_details",
            pinned=_tool_pins(
                "US_QRF_TAIL_CONCENTRATION_TOP_K",
                "US_QRF_TAIL_CONCENTRATION_MAX_TOP_SHARE",
                "US_QRF_TAIL_CONCENTRATION_MIN_NONZERO_RECORDS",
                "US_QRF_SPARSE_NONZERO_SHARE_MAX",
            ),
        ),
        USGateSpec(
            check="stored_inputs_written",
            legacy_name="stored_inputs_written",
            gate="tool:_written_stored_input_verdict_mismatch",
            positional=("dataset_path", "pre_export_stored_inputs"),
            returns="failure_or_none",
        ),
    )


#: The receipt-accounting tolerances the ACS local lane's SSI and Medicaid
#: and ACA take-up gates both take as keywords: how far a receipt residual
#: may sit from its count minus the donor contribution, and a saturated
#: delivery from its capacity.
_LOCAL_TAKE_UP_TOLERANCES = frozenset(
    {"residual_relative_tolerance", "saturated_relative_tolerance"}
)


def _us_local_specs() -> tuple[USGateSpec, ...]:
    refuses = (SystemExit,)
    return (
        # Staging-frame checks at materialize and calibrate: the tool's own
        # refusal helpers, whose SystemExit is the failure.
        USGateSpec(
            check="local_hours_staging",
            legacy_name="local_hours_staging",
            gate="tool:_require_local_hours",
            positional=(FRAME, "staging_summary"),
            refusals=refuses,
            returns="receipt",
        ),
        USGateSpec(
            check="self_employment_identity",
            legacy_name="acs_self_employment_identity",
            gate="tool:_require_acs_self_employment_identity",
            positional=(FRAME,),
            # The tool calls the gate at its default tolerance.
            pinned=_pins("acs_inputs", "ACS_SELF_EMPLOYMENT_IDENTITY_TOLERANCE"),
            refusals=refuses,
            # The refusal returns the passing gate, whose details package
            # records for the bytes it ships.
            returns="result",
        ),
        USGateSpec(
            check="ssi_medicaid_take_up_signal",
            legacy_name="acs_local_ssi_medicaid_take_up_signal",
            gate="tool:acs_local_ssi_medicaid_take_up_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "ssi_medicaid_receipt"},
            # The lane's own tolerances: the check file is their only source.
            parameters=_LOCAL_TAKE_UP_TOLERANCES
            | {"acs_local_ssi_band_relative_tolerance"},
            # The receipt's Medicaid re-grade runs at the gate's default.
            pinned=_pins("medicaid_take_up", "US_MEDICAID_ENROLLMENT_TOLERANCE"),
        ),
        # microcosm#1720: report-only, so the entry is diagnostic and the
        # tool never stops on its verdict.
        USGateSpec(
            check="aca_take_up_signal",
            legacy_name="acs_local_aca_take_up_signal",
            gate="tool:acs_local_aca_take_up_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "aca_receipt"},
            parameters=_LOCAL_TAKE_UP_TOLERANCES
            | {"acs_local_aca_returns_relative_tolerance"},
        ),
        # microcosm#1712 part B: the national SNAP stage on the ACS rows.
        USGateSpec(
            check="snap_take_up_signal",
            legacy_name="acs_local_snap_take_up_signal",
            gate="tool:acs_local_snap_take_up_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "snap_receipt"},
            # The lane's own threshold: the check file is its only source.
            parameters=frozenset({"residual_relative_tolerance"}),
            # The receipt's state re-grade runs at the national tolerance.
            pinned=_pins("snap_state_take_up", "US_SNAP_CASELOAD_TOLERANCE"),
        ),
        # The calibrated artifact's gates at finalize, and package's re-checks.
        USGateSpec(
            check="local_hours_signal",
            legacy_name="acs_local_hours_signal",
            gate="tool:_local_hours_gate",
            positional=(FRAME, "staging_summary"),
        ),
        USGateSpec(
            # Imported inside the finalize stage, so not a tool global; nor
            # are the hours gate and the block-location gate below.
            check="puma_ladder",
            legacy_name="us_puma_ladder",
            gate=f"{_US}.puma_ladder:us_puma_ladder_gate",
            positional=("household", "household_weights"),
            parameters=_PUMA_LADDER_KEYWORDS,
        ),
        USGateSpec(
            check="block_location",
            legacy_name="us_block_location",
            gate=f"{_US}.block_location:us_block_location_gate",
            positional=("household", "location_ladder"),
        ),
        USGateSpec(
            check="hours_worked_signal",
            legacy_name="hours_worked_signal",
            gate=f"{_US}.hours_worked:us_hours_worked_signal_gate",
            positional=(FRAME,),
            arguments={"required_columns": "hours_required_columns"},
            pinned=_pins(
                "hours_worked", "_WORKED_SHARE_BAND", "_MEAN_WEEKLY_HOURS_BAND"
            ),
        ),
        USGateSpec(
            check="take_up_signal",
            legacy_name="acs_local_take_up_signal",
            gate="tool:acs_local_take_up_signal_gate",
            positional=(FRAME,),
            # The lane's own thresholds: the check file is their only source.
            parameters=frozenset(
                {
                    "medicare_aged_share_floor",
                    "discretionary_share_factors",
                    "head_start_share_factors",
                }
            ),
            pinned={
                # The share bands (TANF's): the shared take-up bands, which
                # other entries pin too.
                **_pins("acs_local_take_up", "_SHARE_BANDS"),
                # The donor Head Start share's own band, as the national entry
                # pins it.
                **_pins("sipp_head_start", "_ELIGIBLE_TAKE_UP_SHARE_BAND"),
            },
        ),
        USGateSpec(
            check="immigration_signal",
            legacy_name="acs_local_immigration_signal",
            gate="tool:acs_local_immigration_signal_gate",
            positional=(FRAME,),
            arguments={"time_period": "time_period"},
            # The ACS spine's non-citizen band and the whole file's gate.
            pinned=_IMMIGRATION_COMPOSITION.pinned,
        ),
        USGateSpec(
            check="work_disability_signal",
            legacy_name="acs_local_work_disability_signal",
            gate="tool:acs_local_work_disability_signal_gate",
            positional=(FRAME,),
            arguments={
                "receipt": "work_disability_receipt",
                "require_weeks_worked": "require_weeks_worked",
            },
        ),
        USGateSpec(
            check="income_transfer_signal",
            legacy_name="acs_local_income_transfer_signal",
            gate="tool:acs_local_income_transfer_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "income_transfer_receipt"},
            pinned=_pins("acs_local_income", "ACS_LOCAL_INCOME_REVIEW_BAND"),
        ),
        USGateSpec(
            check="ssi_disability_signal",
            legacy_name="acs_local_ssi_disability_signal",
            gate="tool:acs_local_ssi_disability_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "ssi_disability_receipt"},
            pinned=_pins(
                "acs_local_ssi_disability", "ACS_LOCAL_SSI_DISABILITY_REVIEW_BAND"
            ),
        ),
        USGateSpec(
            check="receipt_anchor_signal",
            legacy_name="acs_local_receipt_anchor_signal",
            gate="tool:acs_local_receipt_anchor_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "receipt_anchors_receipt"},
            pinned=_pins("acs_local_receipt_anchors", "ACS_SNAP_HOUSEHOLD_SHARE_BAND"),
        ),
        # The lane's ESI premium gates grade the pooled frame by row kind
        # (allow_transferred_rows=True), so they bind the lane's own callables,
        # not the shared ESI checks, which keep the default and refuse an ACS
        # row. Each pins the national entry's constants and the band the ACS
        # rows are compared against.
        USGateSpec(
            check="esi_premiums_signal",
            legacy_name="esi_premiums_signal",
            gate="tool:acs_local_esi_premium_signal_gate",
            positional=(FRAME,),
            pinned=_pins(
                "esi_premiums",
                "_POSITIVE_SHARE_BAND",
                "_RAW_MEAN_BAND",
                "_TRANSFERRED_TO_SOURCE_BAND",
            ),
        ),
        USGateSpec(
            check="esi_premiums_anchor",
            legacy_name="esi_premiums_anchor",
            gate="tool:acs_local_esi_premium_anchor_gate",
            positional=(FRAME,),
            arguments={"time_period": "time_period"},
            pinned=_pins(
                "esi_premiums",
                "ANCHOR_RELATIVE_TOLERANCE",
                "_EMPLOYED_SHARE_BAND",
                "_RAW_MEAN_BAND",
                "_TRANSFERRED_PER_MASS_BAND",
            ),
        ),
        # microcosm#1023: the split's two thresholds, which the gate reads
        # clause by clause. The relationship codes are the ACS's own.
        USGateSpec(
            check="spm_unit_signal",
            legacy_name="acs_local_spm_unit_signal",
            gate="tool:acs_local_spm_unit_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "spm_units_receipt"},
            pinned=_pins(
                "acs_local_spm_units",
                "ACS_ADULT_NONRELATIVE_MIN_AGE",
                "_GENERATION_GAP_YEARS",
            ),
        ),
        USGateSpec(
            check="reviewed_fill_consumers",
            legacy_name="acs_local_reviewed_fill_consumers",
            gate="tool:_reviewed_fill_consumer_gate",
            positional=("fill_manifests",),
            arguments={"document": "fill_register"},
        ),
        USGateSpec(
            check="district_ess_collapse",
            legacy_name="district_ess_collapse",
            gate="tool:district_ess_collapse_gate",
            positional=("weight_origin",),
            arguments={"blocking": "district_ess_blocking"},
            parameters=frozenset({"relative_floor", "absolute_floor"}),
            flags={
                "relative_floor": "district_ess_relative_floor",
                "absolute_floor": "district_ess_floor",
            },
            returns="mapping",
            # A blocking collapse records its counts but no failure line.
            failure_lines="tool:district_ess_collapse_failures",
        ),
        # Package's two publisher checks return the gate entry the release's
        # gate summary records, so the binding keeps it as the verdict.
        USGateSpec(
            check="stored_inputs",
            legacy_name="stored_inputs",
            gate="tool:_require_stored_inputs",
            positional=("calibrated_h5",),
            refusals=refuses,
            returns="mapping",
        ),
        USGateSpec(
            check="work_experience_inputs",
            legacy_name="work_experience_inputs",
            gate="tool:require_us_occupation_and_work_experience_inputs",
            positional=("person",),
            arguments={"label": "work_experience_label"},
            refusals=(ValueError,),
            returns="receipt",
        ),
        USGateSpec(
            check="spm_measurement",
            legacy_name="spm_measurement_composition",
            gate="tool:_require_spm_measurement",
            positional=(FRAME,),
            refusals=refuses,
            returns="mapping",
        ),
    )


#: Each part of ``us/checks.json`` to the gates its tool's entries name.
_PART_SPECS: Mapping[str, Callable[[], tuple[USGateSpec, ...]]] = MappingProxyType(
    {
        "base": _us_base_specs,
        "pool": _us_pool_specs,
        "national": _us_national_specs,
        "local": _us_local_specs,
    }
)


def us_gate_specs(part: str) -> tuple[USGateSpec, ...]:
    """The gates a part's ``stage_health`` entries name by ``check``."""

    try:
        build = _PART_SPECS[part]
    except KeyError:
        raise ValueError(
            f"no US gate specs for part {part!r}; declared: {sorted(_PART_SPECS)}."
        ) from None
    return build()


def us_gate_registry(part: str, *, tool: ToolNamespace) -> dict[str, GateBinding]:
    """A fresh registry for one tool's part.

    ``tool`` is the build tool's live ``globals()``, whose names the bindings
    call, so the gate a site calls is the gate the battery calls. Resolves
    every reference now: a name the tool does not have is refused before a
    gate runs.
    """

    return us_check_binding("stage_health", us_gate_specs(part), tool=tool)


@cache
def _us_gates() -> GatesManifest:
    """The committed ``us/checks.json``, read once per process."""

    return load_gates_manifest("us")


def us_declared_thresholds(entry_id: str) -> dict[str, object]:
    """An entry's thresholds in ``us/checks.json``, as its gate takes them.

    The battery routes each threshold a gate takes as a keyword from the
    entry's parameter of the same name, and a gate whose module constant
    went (microcosm#1585 item 11, PR 3d) has no default left in code. A
    caller outside the battery, such as a receipt script or a test, calls
    the gate with these to evaluate it at the declared values. A threshold
    the binding pins to a constant is not among them: the gate reads it.

    Raises:
        ValueError: No entry has ``entry_id``, or its ``parameters.check``
            names no gate of its part.
    """

    entry = next((gate for gate in _us_gates().gates if gate.id == entry_id), None)
    if entry is None:
        raise ValueError(f"us/checks.json declares no entry {entry_id!r}.")
    part = entry.phase.partition(".")[0]
    check = entry.parameters.get("check")
    spec = next((spec for spec in us_gate_specs(part) if spec.check == check), None)
    if spec is None:
        raise ValueError(f"{entry_id}: check {check!r} names no gate of part {part!r}.")
    return {
        key: _routed(entry.parameters[key])
        for key in sorted(spec.parameters)
        if key in entry.parameters
    }


@cache
def us_part_manifest(part: str) -> GatesManifest:
    """One part of ``us/checks.json`` (``base``, ``pool``, ``national`` or
    ``local``): its stages and entries
    (:func:`~microcosm.build.gate_battery.part_manifest`).

    Raises:
        ValueError: If the file declares no such part.
    """

    return part_manifest(load_gates_manifest("us"), part)


def us_part_digests(part: str, registry: Mapping[str, GateBinding]) -> dict[str, str]:
    """The part's three pinned digests, as its run would attest them.

    The digests do not depend on a run's conditions, so the run states each
    condition the part's entries apply under as true.
    """

    gates = us_part_manifest(part)
    run = GateBatteryRun(
        gates,
        release_id="us-gate-part-digest-derivation",
        report_path=Path(os.devnull),
        release_candidate=False,
        registry=registry,
        conditions={
            entry.applies_when.condition: True
            for entry in gates.gates
            if entry.applies_when is not None
        },
    )
    return {
        "gates_manifest_sha256": run.gates_manifest_sha256,
        "policy_sha256": run.policy_sha256,
        "spec_fingerprint": run.spec_fingerprint,
    }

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

Each US check has a name of its own, ``us_<check>``, unique across
countries: :data:`US_CHECK_SPECS` holds one :class:`USGateSpec` per name,
and :func:`microcosm.build.check_registry.check_bindings` (``"us"``) binds
each with a :class:`USCheckBinding`. A check the tools run in several parts
is one spec; the local-area part's six checks that call another function,
or the same function with other arguments, are ``us_local_<check>``.

A binding calls the gate function the gate's site calls, looked up when it
runs. A reference is ``"tool:<name>"`` for a name in the build tool's own
module, where the site looks it up too, so a test that patches the tool's
global reaches both verdicts (the package never imports ``tools/``: the tool
passes its live ``globals()`` when it builds its registry, which works however
the tool was loaded). It is ``"<module>:<name>"`` for a package module; where
the site calls its own imported copy of that function, a test patches both
names. Each
lookup makes new bindings and resolves every reference once up front, so a
misspelt name is refused before a gate runs and no shared registry is
mutated.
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
    "US_CHECK_SPECS",
    "declared_value",
    "resolve_reference",
    "us_declared_thresholds",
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
        check: The check's name, as entries declare it: ``us_<check>``, or
            ``us_local_<check>`` for a local-area check whose spec differs
            from the other parts'.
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
            binding reads one as a failure whose line is its message.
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
    """The binding of one US check: its spec, by the check's name.

    Implements :class:`~microcosm.build.gate_battery.GateBinding`. Its
    ``parameter_keys`` are the thresholds the spec routes or pins, so
    ``validate_gate_parameters`` refuses an unknown key before a gate runs.
    An entry that declares fewer keys than its gate pins fails closed when
    it evaluates.

    Every reference is resolved when the binding is made, so a misspelt
    name is refused before a gate runs, except a ``tool:`` reference made
    without a tool: it stays unresolved (so every US binding can be listed
    without loading a tool), and evaluating the binding raises naming the
    check. The objects are looked up again each time the check evaluates,
    so a test that replaces a function on its module or tool reaches it.

    Args:
        spec: The check's spec; its ``check`` is the binding's name.
        tool: The build tool's namespace (its module, or its live
            ``globals()``) for ``"tool:"`` references.
    """

    def __init__(self, spec: USGateSpec, *, tool: ToolNamespace | None = None) -> None:
        unresolved = []
        for reference in spec.references:
            if tool is None and _split_reference(reference)[0] == _TOOL:
                continue
            try:
                target = resolve_reference(reference, tool=tool)
            except (AttributeError, ImportError, ValueError) as exc:
                unresolved.append(f"{reference} ({exc})")
                continue
            if reference in spec.callables and not callable(target):
                unresolved.append(f"{reference} is not callable")
        if unresolved:
            raise ValueError(f"{spec.check}: unresolved references: {unresolved}.")
        self.name = spec.check
        self._spec = spec
        self._tool = tool
        self.parameter_keys = spec.parameter_keys

    @property
    def spec(self) -> USGateSpec:
        return self._spec

    @property
    def tool(self) -> ToolNamespace | None:
        return self._tool

    def _resolve(self, reference: str) -> object:
        if self._tool is None and _split_reference(reference)[0] == _TOOL:
            raise ValueError(
                f"check {self.name!r} calls {reference!r}, a build tool's "
                "global, but its binding was made without a tool."
            )
        return resolve_reference(reference, tool=self._tool)

    def required_artifacts(self, parameters: Mapping[str, Any]) -> frozenset[str]:
        return self._spec.artifact_keys

    def requires_frame(self, parameters: Mapping[str, Any]) -> bool:
        return self._spec.needs_frame

    def pinned_values(self) -> dict[str, object]:
        """Today's value of each threshold the check pins, as JSON data."""

        return {
            key: declared_value(self._resolve(reference))
            for key, reference in self._spec.pinned.items()
        }

    def evaluate(
        self, context: EvidenceContext, parameters: Mapping[str, Any]
    ) -> GateResult:
        spec = self._spec
        declared = dict(parameters)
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
            today = self._resolve(reference)
            if not _same(declared[key], today):
                raise ValueError(
                    f"check {spec.check!r}: declared {key}={declared_value(declared[key])!r} "
                    f"differs from today's {reference} = {declared_value(today)!r}; "
                    "until the flip the spec must equal today's constant."
                )
        gate = self._resolve(spec.gate)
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
                self._resolve(spec.failure_lines)
                if spec.failure_lines is not None
                else None
            ),
        )
        if (
            isinstance(value, GateResult)
            and value.name == spec.legacy_name
            and value.name != self.name
        ):
            value = replace(value, name=self.name)
        # A result already under the check's name is returned as the gate
        # minted it: a copy would drop the seal the stacked end checks put on
        # their results, which the pool's manifest requires.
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


# ---------------------------------------------------------------------------
# The checks, by the tool that runs them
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
        check=f"us_{check}",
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
            check="us_geography_ladder",
            legacy_name="us_geography_ladder",
            gate="tool:us_geography_ladder_gate",
            positional=("household", "household_weights"),
            parameters=_GEOGRAPHY_LADDER_THRESHOLDS,
        ),
        _block_location(),
        _weights_audit(),
    )


#: Configuration and thresholds the PUMA ladder gate takes as keywords today.
_PUMA_LADDER_KEYWORDS = frozenset(
    {"assign_tract", "nyc_share_bounds", "nyc_share_of_new_york_bounds"}
)

#: The pool and the national release call the same gate for their own period.
_IMMIGRATION_COMPOSITION = USGateSpec(
    check="us_immigration_composition",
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


def _weights_audit() -> USGateSpec:
    """The fit weight audit, which the base and pool tools run.

    It calls the shared :func:`~microcosm.build.gates.weights_audit_gate`,
    the function the shared ``weights_audit`` check calls, over the fits'
    weight records the tool hands the battery.
    """

    return USGateSpec(
        check="us_weights_audit",
        legacy_name="weights_audit",
        gate="microcosm.build.gates:weights_audit_gate",
        arguments={"fit_records": "fit_weight_records"},
        parameters=frozenset({"allowed_unweighted"}),
    )


def _block_location() -> USGateSpec:
    """The block draw's check, which the base, pool and local-area tools run.

    It references the function's own module: the local-area tool imports it
    inside finalize, where no ``tool:`` reference reaches, and each tool's
    name for it is an import of the module's, so every tool calls the same
    function object.
    """

    return USGateSpec(
        check="us_block_location",
        legacy_name="us_block_location",
        gate=f"{_US}.block_location:us_block_location_gate",
        positional=("household", "location_ladder"),
    )


def _puma_ladder() -> USGateSpec:
    """The PUMA ladder's check, which the pool and local-area tools run, by
    its own module as :func:`_block_location` is."""

    return USGateSpec(
        check="us_puma_ladder",
        legacy_name="us_puma_ladder",
        gate=f"{_US}.puma_ladder:us_puma_ladder_gate",
        positional=("household", "household_weights"),
        parameters=_PUMA_LADDER_KEYWORDS,
    )


def _hours_worked_signal() -> USGateSpec:
    """The hours check the pool runtime and the national tool run, by its
    own module: the pool calls it inside its source preparation, and both
    names for it are imports of the module's. The local-area part passes it
    another argument, so its check is ``us_local_hours_worked_signal``."""

    return USGateSpec(
        check="us_hours_worked_signal",
        legacy_name="hours_worked_signal",
        gate=f"{_US}.hours_worked:us_hours_worked_signal_gate",
        positional=(FRAME,),
        pinned=_pins("hours_worked", "_WORKED_SHARE_BAND", "_MEAN_WEEKLY_HOURS_BAND"),
    )


def _us_pool_specs() -> tuple[USGateSpec, ...]:
    return (
        _puma_ladder(),
        _block_location(),
        _hours_worked_signal(),
        _weights_audit(),
        USGateSpec(
            check="us_stacked_completeness",
            legacy_name="us_stacked_completeness",
            gate="tool:stacked_completeness_gate",
            positional=(FRAME,),
            arguments={"tail_manifest": "tail_manifest"},
        ),
        USGateSpec(
            check="us_by_origin_battery",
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
        USGateSpec(
            check="us_spine_agreement",
            legacy_name="us_spine_agreement",
            gate=f"{_US}.spine_agreement:spine_agreement_gate",
            positional=(FRAME,),
            arguments={"registry": "spine_agreement_registry"},
        ),
    )


#: The release-check preflight's module, whose wrappers grade each check.
_PREFLIGHT = f"{_US}.release_gate_preflight"


def _preflight_spec(check: str, wrapper: str, *evidence: str) -> USGateSpec:
    """A preflight check: a wrapper that grades one of the preflight's own
    checks and returns its verdict under the check's name."""

    return USGateSpec(
        check=check,
        legacy_name=check,
        gate=f"{_PREFLIGHT}:{wrapper}",
        positional=evidence,
    )


def _us_release_check_preflight_specs() -> tuple[USGateSpec, ...]:
    """The checks Route A's release-check preflight
    (``tools/preflight_us_release_gates.py``) runs before a release solve.

    Four take a check the preflight graded before its stage ran: the selection
    carryover, whose mapping also gives the selected households every other
    check grades; the smoke-probe audit, which its support and thin-support
    entries both grade; and the SPM composition, whose unreadable inputs mean
    no evidence rather than a failure.
    """

    return (
        _preflight_spec(
            "us_preflight_selection_carryover",
            "selection_carryover_verdict",
            "selection_carryover",
        ),
        _preflight_spec(
            "us_preflight_capital_gains_tail",
            "capital_gains_tail_verdict",
            "base_frame",
        ),
        _preflight_spec(
            "us_preflight_zero_support",
            "zero_support_verdict",
            "selected_frame",
            "target_specs",
        ),
        _preflight_spec(
            "us_preflight_export_mass_parity_risk",
            "export_mass_parity_risk_verdict",
            "export_mass_parity_gate",
            "pool_on_terms",
            "reference_on_terms",
        ),
        _preflight_spec(
            "us_preflight_smoke_probe_support",
            "smoke_probe_support_verdict",
            "smoke_probe_support",
        ),
        _preflight_spec(
            "us_preflight_smoke_probe_thin_support",
            "smoke_probe_thin_support_verdict",
            "smoke_probe_support",
        ),
        _preflight_spec(
            "us_preflight_spm_composition",
            "spm_composition_verdict",
            "spm_composition",
        ),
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
            check="us_validation_input_coverage",
            legacy_name="us_validation_input_coverage",
            gate="tool:us_validation_input_coverage_gate",
        ),
        USGateSpec(
            check="us_register_consistency",
            legacy_name="us_register_consistency",
            gate="tool:us_register_consistency_gate",
            arguments={
                "degenerate_reviewed_exclusions": "degenerate_reviewed_exclusions",
                "documented_absent_inputs": "documented_absent_inputs",
                "nonconstant_required_columns": "nonconstant_required_columns",
            },
        ),
        # The loaded Chronicle feed against the committed pin; a mismatch is
        # a failure line (2.1 · 4).
        USGateSpec(
            check="us_ledger_feed_pin",
            legacy_name="ledger_feed_pin",
            gate="tool:_us_ledger_feed_pin_mismatches",
            positional=("ledger_facts_sha256",),
            arguments={
                "manifest_sha256": "ledger_manifest_sha256",
                "pin": "ledger_feed_pin",
            },
            returns="failures",
        ),
        USGateSpec(
            check="us_esi_anchor_feed",
            legacy_name="esi_anchor_feed",
            gate="tool:us_esi_premiums_anchor_feed_mismatches",
            positional=("ledger_facts",),
            returns="failures",
        ),
        # The compiled targets that --allow-unaged-dollar-targets let in
        # (2.1 · 4).
        USGateSpec(
            check="us_dollar_target_aging",
            legacy_name="dollar_target_aging",
            gate="tool:_unaged_dollar_target_failures",
            positional=("target_registry",),
            returns="failures",
        ),
        USGateSpec(
            check="us_target_parity",
            legacy_name="us_release_target_parity",
            gate="tool:us_release_target_parity_gate",
            positional=("target_parity_registry",),
        ),
        USGateSpec(
            check="us_target_profile_coverage",
            legacy_name="target_profile_coverage",
            gate="tool:target_profile_coverage_gate",
            positional=("target_specs", "target_coverage_requirements"),
        ),
        # The staged stages' signal gates.
        USGateSpec(
            check="us_capital_gains_tail_survives_selection",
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
        _hours_worked_signal(),
        USGateSpec(
            check="us_base_population_scale",
            legacy_name="base_population_scale",
            gate="tool:_base_population_scale_gate",
            positional=(FRAME,),
            arguments={"mass_repair": "base_population_mass_repair"},
            pinned=_tool_pins("US_BASE_PERSON_POPULATION_MAX_ABS_RELATIVE_ERROR"),
        ),
        USGateSpec(
            check="us_reported_coverage_vintage_signal",
            legacy_name="reported_coverage_vintage_signal",
            gate="tool:us_reported_coverage_vintage_signal_gate",
            positional=(FRAME,),
            parameters=frozenset({"us_reported_coverage_vintage_gate_min_rows"}),
        ),
        USGateSpec(
            check="us_scf_wealth_signal",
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
            check="us_ssi_take_up",
            legacy_name="ssi_take_up",
            gate="tool:us_ssi_take_up_gate",
            positional=("ssi_take_up_diagnostics",),
            arguments={"targets": "ssi_band_targets"},
            # The slack on each band's documented prior.
            pinned=_pins("ssi_take_up", "_PRIOR_EPSILON"),
        ),
        USGateSpec(
            check="us_health_input_signal",
            legacy_name="health_input_signal",
            gate="tool:_health_input_signal_gate",
            positional=(FRAME,),
        ),
        USGateSpec(
            check="us_medicaid_take_up",
            legacy_name="medicaid_take_up",
            gate="tool:us_medicaid_take_up_gate",
            positional=("medicaid_take_up_diagnostics",),
            parameters=frozenset({"tolerance"}),
        ),
        USGateSpec(
            check="us_snap_state_take_up",
            legacy_name="snap_state_take_up",
            gate="tool:us_snap_state_take_up_gate",
            positional=("snap_state_take_up_diagnostics",),
            parameters=frozenset({"tolerance"}),
        ),
        USGateSpec(
            check="us_degenerate_input_signal",
            legacy_name="degenerate_input_signal",
            gate="tool:_degenerate_input_signal_gate",
            positional=(FRAME, "policyengine_engine"),
        ),
        USGateSpec(
            check="us_ecps_parity",
            legacy_name="parity",
            gate="tool:_ecps_parity_gate",
            positional=(FRAME,),
        ),
        # After the solve: the terminal batch and the export checks.
        USGateSpec(
            check="us_exact_k_puf_capital_gains_tail",
            legacy_name="exact_k_puf_capital_gains_tail",
            gate="tool:_exact_k_puf_tail_support_gate",
            positional=(FRAME, "exact_k_support"),
        ),
        USGateSpec(
            check="us_ssi_take_up_delivery",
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
            check="us_release_gate_failures",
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
            check="us_release_zero_support_targets",
            legacy_name="release_zero_support_targets",
            gate="tool:_release_zero_support_target_failures",
            positional=("calibration_result", "target_compilation"),
            arguments={"target_registry": "release_gates_target_registry"},
            returns="failures",
        ),
        USGateSpec(
            check="us_release_critical_target_fit",
            legacy_name="release_critical_target_fit",
            gate="tool:_release_critical_target_fit_failures",
            positional=("calibration_result",),
            arguments={"target_registry": "release_gates_target_registry"},
            returns="failures",
        ),
        USGateSpec(
            check="us_release_soi_table_1_4_national_dollar_fit",
            legacy_name="release_soi_table_1_4_national_dollar_fit",
            gate="tool:_release_soi_table_1_4_national_dollar_fit_failures",
            positional=("calibration_result",),
            arguments={"target_registry": "release_gates_target_registry"},
            returns="failures",
        ),
        USGateSpec(
            check="us_spm_composition",
            legacy_name="spm_composition",
            gate="tool:_spm_composition_gate_failures",
            positional=(FRAME,),
            arguments={"stage": "spm_composition_stage"},
            returns="failures_and_details",
        ),
        USGateSpec(
            check="us_stored_inputs",
            legacy_name="stored_inputs",
            gate="tool:_stored_input_gate_failures",
            positional=(FRAME,),
            arguments={"stage": "stored_inputs_stage"},
            returns="failures_and_details",
        ),
        USGateSpec(
            check="us_release_input_coverage",
            legacy_name="us_release_input_coverage",
            gate="tool:us_release_input_coverage_gate",
            positional=(FRAME, "release_engine"),
        ),
        USGateSpec(
            check="us_esi_premiums_anchor",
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
            check="us_infant_support_signal",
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
            check="us_export_input_mass_parity",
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
            check="us_qrf_tail_concentration",
            legacy_name="tail_concentration",
            gate="tool:_qrf_tail_concentration_check",
            positional=(FRAME,),
            arguments={"base_dataset_sha256": "base_dataset_sha256"},
            returns="result_and_details",
            pinned=_tool_pins(
                "US_QRF_TAIL_CONCENTRATION_TOP_K",
                "US_QRF_TAIL_CONCENTRATION_MAX_TOP_SHARE",
                "US_QRF_TAIL_CONCENTRATION_MIN_NONZERO_RECORDS",
                "US_QRF_SPARSE_NONZERO_SHARE_MAX",
            ),
        ),
        # The reviewed exclusions' match with the columns the tail check
        # measured, read from the mismatch the tool computes beside it.
        USGateSpec(
            check="us_qrf_tail_register_current",
            legacy_name="qrf_tail_register_current",
            gate="tool:_qrf_tail_register_failures",
            positional=("qrf_tail_register_mismatch",),
            returns="failures",
        ),
        # The final Medicaid measurement's guard lines: ``quarantined`` picks
        # the entry's own, the line of a measurement set aside after the final
        # SSI take-up law failed, or the line of an evaluation that crashed.
        USGateSpec(
            check="us_medicaid_final_diagnostics",
            legacy_name="medicaid_final_diagnostics",
            gate="tool:_medicaid_final_diagnostics_lines",
            positional=("medicaid_guard_failures", "medicaid_measurement_quarantined"),
            parameters=frozenset({"quarantined"}),
            returns="failures",
        ),
        USGateSpec(
            check="us_stored_inputs_written",
            legacy_name="stored_inputs_written",
            gate="tool:_written_stored_input_verdict_mismatch",
            positional=("dataset_path", "pre_export_stored_inputs"),
            returns="failure_or_none",
        ),
    )


def _us_national_release_specs() -> tuple[USGateSpec, ...]:
    """Certification's own checks (the ``national_release`` part).

    The national tool runs them when it certifies a build, each on the
    evidence certification computed: the reform-coverage probes' verdict, the
    source-coverage gate and the take-up participation record.
    """

    return (
        USGateSpec(
            check="us_reform_coverage_probes",
            legacy_name="us_reform_coverage_smoke",
            gate="tool:_reform_coverage_probe_verdict",
            positional=("reform_coverage_smoke_gate",),
        ),
        USGateSpec(
            check="us_release_source_coverage",
            legacy_name="source_coverage",
            gate="tool:_source_coverage_failures",
            positional=("source_coverage_gate",),
            returns="failures",
        ),
        USGateSpec(
            check="us_release_take_up_not_count_calibrated",
            legacy_name="take_up_not_count_calibrated",
            gate="tool:_stale_count_calibrated_failures",
            positional=("take_up_participation",),
            returns="failures",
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
    donor = f"{_US}.donor_limitations"
    return (
        # The donor's five inherited limitations, measured at materialize
        # (tracker task 3.1 · 8). Report-only: each entry is diagnostic, and
        # finalize keeps a limitation in the register unless its check passed.
        USGateSpec(
            check="us_donor_aged_ssi_band",
            legacy_name="us_donor_aged_ssi_band",
            gate=f"{donor}:donor_aged_ssi_check",
            positional=("donor_aged_ssi_band",),
            # The SSI take-up delivery tolerance the national build grades
            # the band by.
            pinned=_pins(
                "ssi_take_up", "US_SSI_TAKE_UP_BAND_DELIVERY_RELATIVE_TOLERANCE"
            ),
        ),
        USGateSpec(
            check="us_donor_miscellaneous_loss_returns",
            legacy_name="us_donor_miscellaneous_loss_returns",
            gate=f"{donor}:donor_miscellaneous_loss_check",
            positional=("donor_miscellaneous_loss",),
            # The lane's own threshold: the check file is its only source.
            parameters=frozenset({"loss_return_ratio_ceiling"}),
        ),
        USGateSpec(
            check="us_donor_tip_return_count",
            legacy_name="us_donor_tip_return_count",
            gate=f"{donor}:donor_tip_returns_check",
            positional=("donor_tip_returns",),
            parameters=frozenset({"relative_shortfall_tolerance"}),
        ),
        USGateSpec(
            check="us_donor_dense_selection",
            legacy_name="us_donor_dense_selection",
            gate=f"{donor}:donor_dense_selection_check",
            positional=("donor_dataset_selection",),
        ),
        USGateSpec(
            check="us_donor_social_security_erasure",
            legacy_name="us_donor_social_security_erasure",
            gate=f"{donor}:donor_social_security_check",
            positional=("donor_social_security",),
            parameters=frozenset({"aged_receipt_share_floor"}),
        ),
        # Staging-frame checks at materialize and calibrate: the tool's own
        # refusal helpers, whose SystemExit is the failure.
        USGateSpec(
            check="us_local_hours_staging",
            legacy_name="local_hours_staging",
            gate="tool:_require_local_hours",
            positional=(FRAME, "staging_summary"),
            refusals=refuses,
            returns="receipt",
        ),
        USGateSpec(
            check="us_self_employment_identity",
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
            check="us_ssi_medicaid_take_up_signal",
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
            check="us_aca_take_up_signal",
            legacy_name="acs_local_aca_take_up_signal",
            gate="tool:acs_local_aca_take_up_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "aca_receipt"},
            parameters=_LOCAL_TAKE_UP_TOLERANCES
            | {"acs_local_aca_returns_relative_tolerance"},
        ),
        # microcosm#1712 part B: the national SNAP stage on the ACS rows.
        USGateSpec(
            check="us_local_snap_take_up_signal",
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
            check="us_local_hours_signal",
            legacy_name="acs_local_hours_signal",
            gate="tool:_local_hours_gate",
            positional=(FRAME, "staging_summary"),
        ),
        # Imported inside the finalize stage, so not tool globals: the PUMA
        # ladder, the block location and the hours check below.
        _puma_ladder(),
        _block_location(),
        USGateSpec(
            check="us_local_hours_worked_signal",
            legacy_name="hours_worked_signal",
            gate=f"{_US}.hours_worked:us_hours_worked_signal_gate",
            positional=(FRAME,),
            arguments={"required_columns": "hours_required_columns"},
            pinned=_pins(
                "hours_worked", "_WORKED_SHARE_BAND", "_MEAN_WEEKLY_HOURS_BAND"
            ),
        ),
        USGateSpec(
            check="us_local_take_up_signal",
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
            check="us_immigration_signal",
            legacy_name="acs_local_immigration_signal",
            gate="tool:acs_local_immigration_signal_gate",
            positional=(FRAME,),
            arguments={"time_period": "time_period"},
            # The ACS spine's non-citizen band and the whole file's gate.
            pinned=_IMMIGRATION_COMPOSITION.pinned,
        ),
        USGateSpec(
            check="us_work_disability_signal",
            legacy_name="acs_local_work_disability_signal",
            gate="tool:acs_local_work_disability_signal_gate",
            positional=(FRAME,),
            arguments={
                "receipt": "work_disability_receipt",
                "require_weeks_worked": "require_weeks_worked",
            },
        ),
        USGateSpec(
            check="us_income_transfer_signal",
            legacy_name="acs_local_income_transfer_signal",
            gate="tool:acs_local_income_transfer_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "income_transfer_receipt"},
            pinned=_pins("acs_local_income", "ACS_LOCAL_INCOME_REVIEW_BAND"),
        ),
        USGateSpec(
            check="us_ssi_disability_signal",
            legacy_name="acs_local_ssi_disability_signal",
            gate="tool:acs_local_ssi_disability_signal_gate",
            positional=(FRAME,),
            arguments={"receipt": "ssi_disability_receipt"},
            pinned=_pins(
                "acs_local_ssi_disability", "ACS_LOCAL_SSI_DISABILITY_REVIEW_BAND"
            ),
        ),
        USGateSpec(
            check="us_receipt_anchor_signal",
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
            check="us_local_esi_premiums_signal",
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
            check="us_local_esi_premiums_anchor",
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
            check="us_spm_unit_signal",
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
            check="us_reviewed_fill_consumers",
            legacy_name="acs_local_reviewed_fill_consumers",
            gate="tool:_reviewed_fill_consumer_gate",
            positional=("fill_manifests",),
            arguments={"document": "fill_register"},
        ),
        # Finalize's own two decisions, entries since 2.1 · 5.
        USGateSpec(
            check="us_local_calibration_result",
            legacy_name="calibration",
            gate="tool:_calibration_result_gate",
            positional=("calibration_summary",),
            arguments={"target_loss_cap": "target_loss_cap"},
            parameters=frozenset({"mass_tolerance"}),
        ),
        USGateSpec(
            check="us_local_consumer_readiness",
            legacy_name="consumer_ready",
            gate="tool:_consumer_readiness_gate",
            positional=("consumer_export", "spine_qa"),
        ),
        USGateSpec(
            check="us_district_ess_collapse",
            legacy_name="district_ess_collapse",
            gate="tool:_district_ess_collapse_check",
            positional=("weight_origin",),
            parameters=frozenset({"relative_floor", "absolute_floor"}),
            flags={
                "relative_floor": "district_ess_relative_floor",
                "absolute_floor": "district_ess_floor",
            },
            returns="mapping",
            # Report only, the entry passes an entry it could not evaluate
            # and keeps the reason in its failures; a result that passes must
            # name nothing, so the binding reads no line from them.
            failure_lines="tool:district_ess_collapse_failures",
        ),
        # Package's two publisher checks return the gate entry the release's
        # gate summary records, so the binding keeps it as the verdict.
        USGateSpec(
            check="us_local_stored_inputs",
            legacy_name="stored_inputs",
            gate="tool:_require_stored_inputs",
            positional=("calibrated_h5",),
            refusals=refuses,
            returns="mapping",
        ),
        USGateSpec(
            check="us_work_experience_inputs",
            legacy_name="work_experience_inputs",
            gate="tool:require_us_occupation_and_work_experience_inputs",
            positional=("person",),
            arguments={"label": "work_experience_label"},
            refusals=(ValueError,),
            returns="receipt",
        ),
        USGateSpec(
            check="us_spm_measurement",
            legacy_name="spm_measurement_composition",
            gate="tool:_require_spm_measurement",
            positional=(FRAME,),
            refusals=refuses,
            returns="mapping",
        ),
    )


#: The release contract's checks of a source-enrichment candidate.
_SOURCE_ENRICHMENT = "microcosm.data.source_enrichment"


def _source_enrichment_spec(check: str, function: str) -> USGateSpec:
    """A source-enrichment check: one of the contract's check functions,
    given the folder it reads (``SourceEnrichmentContext``) and returning
    its failures."""

    return USGateSpec(
        check=check,
        legacy_name=check,
        gate=f"{_SOURCE_ENRICHMENT}:{function}",
        positional=("source_enrichment",),
        returns="failures",
    )


def _us_source_enrichment_specs() -> tuple[USGateSpec, ...]:
    """The checks the source-enrichment tools run (tracker task 3.1 · 10):
    the release contract's checks of an enrichment, one entry each.

    ``tools/build_us_spm_role_enrichment.py`` and
    ``tools/build_us_receipt_enrichment_release.py`` run the first six on
    the pending candidate, and the compatibility and producer checks on the
    certified folder, which requires both.
    """

    return tuple(
        _source_enrichment_spec(check, function)
        for check, function in (
            ("us_source_enrichment_release_layout", "check_release_layout"),
            ("us_source_enrichment_parent_pins", "check_parent_pins"),
            ("us_source_enrichment_added_columns", "check_added_columns"),
            ("us_source_enrichment_preservation", "check_preservation"),
            (
                "us_source_enrichment_receipt_qualification",
                "check_receipt_qualification",
            ),
            ("us_source_enrichment_spm_role_evidence", "check_spm_role_evidence"),
            ("us_source_enrichment_compatibility", "check_compatibility_status"),
            ("us_source_enrichment_producer_identity", "check_producer_identity"),
        )
    )


def _us_promotion_specs() -> tuple[USGateSpec, ...]:
    """The promotion parts' checks: where the build came from, and the build
    against its release's current build.

    Both US releases' promotion entries name them; each comparison entry's
    ``release`` picks the reader of the two build folders. The build
    verification command (3.1 · 1) gives every artifact these read.
    """

    return (
        USGateSpec(
            check="us_build_commit_on_main",
            legacy_name="build_commit_on_main",
            gate="microcosm.build.build_commit_check:build_commit_on_main",
            positional=("build_commit_evidence",),
        ),
        USGateSpec(
            check="us_reference_is_current_build",
            legacy_name="reference_is_current_build",
            gate="microcosm.build.build_commit_check:reference_is_current_build",
            positional=("candidate_build_folder",),
        ),
        USGateSpec(
            check="us_current_build_comparison",
            legacy_name="current_build_comparison",
            gate="microcosm.build.current_build_comparison:current_build_comparison",
            arguments={
                "candidate_folder": "candidate_build_folder",
                "current_build_folder": "current_build_folder",
                "current_build_absent_reason": "current_build_absent_reason",
                "candidate_check_results": "build_check_results",
            },
            parameters=frozenset(
                {
                    "release",
                    "tolerance",
                    "strictly_lower",
                    "same_target_rows",
                    "minimum_current_target_share",
                }
            ),
        ),
    )


def _check_specs() -> Mapping[str, USGateSpec]:
    """Every US check's spec by its name, from the checks each tool runs.

    A check two tools run is one spec, declared with each tool's checks;
    two different specs under one name are refused, so a check whose spec
    differs in one part takes a name of its own (``us_local_<check>``).
    """

    specs: dict[str, USGateSpec] = {}
    for spec in (
        *_us_base_specs(),
        *_us_pool_specs(),
        *_us_release_check_preflight_specs(),
        *_us_national_specs(),
        *_us_national_release_specs(),
        *_us_local_specs(),
        *_us_source_enrichment_specs(),
        *_us_promotion_specs(),
    ):
        if spec.check in specs and specs[spec.check] != spec:
            raise ValueError(
                f"US check {spec.check!r} is declared with two different specs."
            )
        specs[spec.check] = spec
    return MappingProxyType(specs)


#: Every US check's spec by its name (:func:`check_bindings` binds them).
US_CHECK_SPECS: Mapping[str, USGateSpec] = _check_specs()


@cache
def _us_gates() -> GatesManifest:
    """The committed ``us/checks.json``, read once per process."""

    return load_gates_manifest("us")


def us_declared_thresholds(entry_id: str) -> dict[str, object]:
    """An entry's thresholds in ``us/checks.json``, as its check takes them.

    The battery routes each threshold a check takes as a keyword from the
    entry's parameter of the same name. A caller outside the battery, such
    as a stage that records in its receipt a threshold its entry's check
    grades against, or a test, reads the declared value here, so it holds
    the value the battery hands the check. A threshold the spec pins to a
    constant is not among them: the check reads that constant.

    Raises:
        ValueError: No entry has ``entry_id``, or its check has no spec.
    """

    entry = next((gate for gate in _us_gates().gates if gate.id == entry_id), None)
    if entry is None:
        raise ValueError(f"us/checks.json declares no entry {entry_id!r}.")
    spec = US_CHECK_SPECS.get(entry.gate)
    if spec is None:
        raise ValueError(f"{entry_id}: no US check is named {entry.gate!r}.")
    return {
        key: _routed(entry.parameters[key])
        for key in sorted(spec.parameters)
        if key in entry.parameters
    }


@cache
def us_part_manifest(part: str) -> GatesManifest:
    """One part of ``us/checks.json`` (``base``, ``pool``,
    ``release_check_preflight``, ``national``, ``national_release``,
    ``local``, ``source_enrichment`` or a promotion part): its stages and
    entries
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

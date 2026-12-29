"""Every entry's outcome on fixed evidence, to compare two check registries.

The comparison tests run each US part and the UK file through the battery
with the same evidence and stand-in gates, and compare every entry's status,
failure lines, details, reason, evidence digest, and whether it blocks or is
waived, leaving out the check name the entry declares. A file recorded with
the registry before the US and UK checks took unique names holds the other
side.

The functions take the registry, and the specs whose gates to replace, as
arguments, so one copy of this module records the file with the older
registry and the tests compare against it with the current one.
"""

from __future__ import annotations

import hashlib
import importlib
import tempfile
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from types import ModuleType
from typing import Any

from microcosm.build.gate_battery import (
    EvidenceContext,
    GateBatteryRun,
    GateBinding,
    GateOutcome,
)
from microcosm.build.gates import GateResult

#: The release id the comparison runs attest.
COMPARISON_RELEASE_ID = "check-outcome-comparison"
#: The frame every US check is handed; the stand-in gates never read it.
US_FRAME_STAND_IN = "frame stand-in"

SetItem = Callable[[MutableMapping[str, Any], str, Any], None]


def _gate_namespace(tool: ModuleType, reference: str) -> tuple[dict, str]:
    namespace, _, name = reference.partition(":")
    if namespace == "tool":
        return vars(tool), name
    return vars(importlib.import_module(namespace)), name


def _stand_in_fails(function_name: str) -> bool:
    """Whether the stand-in for this function fails: about half do, by the
    name alone, so a check added or renamed changes no other check's."""

    return hashlib.sha256(function_name.encode()).digest()[0] % 2 == 1


def install_stand_in_gates(
    specs: Iterable[Any], tool: ModuleType, set_item: SetItem
) -> None:
    """Replace the gate each US spec calls with a fixed stand-in verdict.

    The gates fail by the name of the function each calls
    (:func:`_stand_in_fails`), so the failing set does not depend on the check
    names. A failing refusal-style check raises its refusal instead of
    returning. A function that reads an argument from the frame gives nothing,
    because the frame is a stand-in too; the older registry's specs have none.

    Raises:
        ValueError: If two specs call one function but read its return value
            differently, so no one stand-in serves both.
    """

    targets: dict[tuple[int, str], tuple[dict, str, Any]] = {}
    for spec in specs:
        namespace, name = _gate_namespace(tool, spec.gate)
        key = (id(namespace), name)
        if key in targets:
            earlier = targets[key][2]
            if (earlier.returns, earlier.legacy_name, earlier.refusals) != (
                spec.returns,
                spec.legacy_name,
                spec.refusals,
            ):
                raise ValueError(
                    f"{spec.check} and {earlier.check} call {name} but read it "
                    "differently."
                )
            continue
        targets[key] = (namespace, name, spec)
    for namespace, name, spec in targets.values():
        failed = _stand_in_fails(name)
        lines = [f"{name}: stand-in failure."] if failed else []
        result = GateResult(
            name=spec.legacy_name, passed=not failed, failures=tuple(lines)
        )
        if failed and spec.refusals:

            def gate(*args, _refusal=spec.refusals[0], _line=lines[0], **kwargs):
                raise _refusal(_line)

        else:
            value = {
                "result": result,
                "receipt": {"passed": True},
                "failures": lines,
                "failures_and_details": (lines, {"stand_in": True}),
                "result_and_details": (result, {"stand_in": True}),
                "failure_or_none": lines[0] if lines else None,
                "mapping": {"passed": not failed, "failures": lines},
            }[spec.returns]

            def gate(*args, _value=value, **kwargs):
                return _value

        set_item(namespace, name, gate)
        for reference in getattr(spec, "frame_arguments", {}).values():
            reader, reader_name = _gate_namespace(tool, reference)
            set_item(reader, reader_name, lambda _frame: None)


def _artifact_keys(gates: Any, registry: Mapping[str, GateBinding]) -> set[str]:
    keys: set[str] = set()
    for entry in gates.gates:
        binding = registry.get(entry.gate)
        if binding is not None:
            keys |= set(binding.required_artifacts(entry.parameters))
    return keys


def us_comparison_context(
    gates: Any, registry: Mapping[str, GateBinding]
) -> EvidenceContext:
    """A string for every artifact and the frame, and no fit records.

    The fit weight audit is the one US check whose real gate runs; with no
    records it passes.
    """

    artifacts: dict[str, object] = {
        key: f"{key} stand-in" for key in _artifact_keys(gates, registry)
    }
    artifacts["fit_weight_records"] = []
    return EvidenceContext(frame=US_FRAME_STAND_IN, artifacts=artifacts)


def uk_comparison_context(
    gates: Any, registry: Mapping[str, GateBinding]
) -> EvidenceContext:
    """An empty mapping for every artifact, a receipt naming only its stage
    for every stage an entry reads, and no frame."""

    artifacts: dict[str, object] = {key: {} for key in _artifact_keys(gates, registry)}
    artifacts["stage_evidence"] = {
        str(entry.parameters["stage"]): {"stage": str(entry.parameters["stage"])}
        for entry in gates.gates
        if "stage" in entry.parameters
    }
    return EvidenceContext(frame=None, artifacts=artifacts)


def _record(outcome: GateOutcome, *, blocking: bool, waived: bool) -> dict:
    record = outcome.to_payload()
    record.pop("gate")
    record["evidence_sha256"] = outcome.evidence_sha256
    record["blocking"] = blocking
    record["waived"] = waived
    return record


def comparison_outcomes(
    gates: Any, registry: Mapping[str, GateBinding], context: EvidenceContext
) -> dict[str, dict]:
    """Every entry's outcome record, by entry id, from one run of every phase.

    The run is a release candidate, every condition holds, and every waivable
    entry is waived. It runs every phase and never enforces, so no block
    stops a later phase.
    """

    conditions = {
        entry.applies_when.condition: True
        for entry in gates.gates
        if entry.applies_when is not None
    }
    waivers = {entry.id: ("comparison",) for entry in gates.gates if entry.waivable}
    records: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as directory:
        run = GateBatteryRun(
            gates,
            release_id=COMPARISON_RELEASE_ID,
            report_path=f"{directory}/report.json",
            release_candidate=True,
            registry=registry,
            conditions=conditions or None,
            waivers=waivers or None,
        )
        for phase in gates.phases:
            report = run.run_phase(phase, context)
            blocking = {
                outcome.entry.id for outcome in run.blocking_outcomes(report.outcomes)
            }
            for outcome in report.outcomes:
                records[outcome.entry.id] = _record(
                    outcome,
                    blocking=outcome.entry.id in blocking,
                    waived=outcome.entry.id in waivers,
                )
    return records

"""One part's check run: the stages a build calls, and its ``check_results.json``.

A US build tool runs the checks of one part of its country's ``checks.json``
(``base``, ``national`` or ``local``). The tool opens the part's run with
:func:`open_check_run` and holds it open while it builds. At each place where
it has made what a stage's checks read, it calls :func:`run_stage` with the
stage's name and its evidence; the call evaluates every entry of the stage,
and the run stops the build when an entry blocks under the run's settings.
The tool names stages, never entry ids: ``checks.json`` says which entries a
stage holds.

The run writes one ``check_results.json`` (``CheckResultsV1`` of
``microcosm.diagnostics``, with one part) when it finishes or stops. A tool
whose steps run as separate processes opens one run per step process: each
saves the stages it recorded (:meth:`CheckRun.save`), and each later process
carries the files of the steps before it (``carry_from``), so the process
that finishes or stops records the part whole.

The rules a run follows, over
:class:`~microcosm.build.gate_battery.GateBatteryRun`'s methods:

- A stage is decided when its own call evaluates it, or, when the call names
  a later stage in ``decide_at``, when that later stage's call is made. Until
  then it is ``pending``.
- A run has a mode (``CheckGroupMode``): ``enforce``, ``report`` or
  ``skip``. When a decided stage blocks and the run enforces, the call decides
  every waiting stage, closes the run, writes the finished file and raises
  :class:`StageBlockedError`. A ``report`` run (a dry run, an evidence build,
  or a build run with ``--checks report``) records every stage and goes on;
  :meth:`CheckRun.report_block` gives the stop it did not raise. A ``skip``
  run evaluates and records nothing, saves and carries nothing, and finishes
  its part with no stages.
- Closing a run goes through the part's stages in file order. A stage no call
  decided, at or before the stage where the run stops (every one, when it
  doesn't stop), is decided then: each entry without an outcome is
  ``not_applicable`` where the run's conditions exempt it and
  ``evidence_absent`` otherwise, which blocks a release candidate. A stage
  after the stop that no call decided is ``unreached``. On a run that
  enforces, the first stage in file order that blocks is where the run stops.
- A process that carries earlier steps decides their stages again under its
  own waivers, reduction and mode when it closes the run. A saved step's mode
  is not compared when it is read: a stage a ``report`` run saved blocks in an
  enforcing run that carries it.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources as importlib_resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

from microcosm.build.country_spec import (
    GateSelectionSpec,
    GatesManifest,
    SizeDependence,
    _country_resource_path,
)

# The runner's private rules for an exempt entry and for a measured failure
# are used as they are, so a run cannot drift from them.
from microcosm.build.gate_battery import (
    EvidenceContext,
    GateBatteryBlockedError,
    GateBatteryRun,
    GateBinding,
    GateOutcome,
    GateStatus,
    ReducedBuild,
    _exemption,
    _json_safe,
    _measured_failure,
    reduced_build_record,
)
from microcosm.build.gates import GateResult
from microcosm.diagnostics.check_constants import CHECK_GROUP_MODES, CheckGroupMode
from microcosm.diagnostics.check_results import (
    CHECK_RESULTS_KIND,
    CHECK_RESULTS_SCHEMA_VERSION,
    CheckResultsV1,
)

__all__ = [
    "CHECKS_FILE_PATH",
    "CHECK_RESULTS_FILENAME",
    "SKIPPED_CHECK_LINE",
    "STEP_CHECK_RESULTS_DIRECTORY",
    "CheckRun",
    "StageBlockedError",
    "StageResult",
    "checks_file_record",
    "current_check_run",
    "open_check_run",
    "recorded_part_policy",
    "run_stage",
]

#: The file a tool writes a part's finished check results to, in its output
#: or checkpoint directory.
CHECK_RESULTS_FILENAME = "check_results.json"
#: The directory, in a checkpoint directory, where each step process of a
#: tool whose steps run as separate processes saves ``<step>.json``.
STEP_CHECK_RESULTS_DIRECTORY = "check_results"

#: The repository path of a country's check file, from the repository root.
CHECKS_FILE_PATH = "packages/microcosm-build/src/microcosm/build/{country}/checks.json"

#: The failure line of each entry a skipped run's stage call names.
SKIPPED_CHECK_LINE = "skipped: the run's build checks are skipped (--checks skip)"

#: The fields of a saved outcome row that the outcome itself decides. The
#: others (``blocking``, ``waived``) follow from the run's settings, which a
#: later process applies again.
_OUTCOME_FIELDS = (
    "entry",
    "check",
    "criticality",
    "status",
    "reduced_build_record",
    "reason",
    "failures",
    "details",
    "evidence_sha256",
)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _atomic_write_json(target: Path, payload: Mapping[str, object]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)


def checks_file_record(country: str) -> dict[str, object]:
    """The ``checks_file`` a part's results describe: the country's packaged
    ``checks.json``.

    ``path`` is the file's fixed repository path, the same in every process;
    ``sha256`` is the digest of the file's bytes and ``version`` the file's
    own ``version``.

    Raises:
        FileNotFoundError: The country packages no ``checks.json``.
        ValueError: The file holds no positive integer ``version``.
    """

    root = Path(str(importlib_resources.files("microcosm.build").joinpath(country)))
    source = _country_resource_path(root, "checks.json")
    content = source.read_bytes()
    version = json.loads(content.decode("utf-8")).get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"{source} holds no positive integer version.")
    return {
        "path": CHECKS_FILE_PATH.format(country=country),
        "sha256": hashlib.sha256(content).hexdigest(),
        "version": version,
    }


def recorded_part_policy(path: Path, *, part: str | None = None) -> tuple[str, str]:
    """The one finished part a part file holds: its name and the
    ``run.policy_sha256`` it ran under.

    A build manifest records each of its release's parts by this digest,
    copied from the part's own file (``code.check_parts``, tracker task
    2.1 · 6), and the release contract compares the build's
    ``check_results.json`` with it.

    Args:
        path: A ``check_results.json`` file one part's run wrote.
        part: The part the file must hold, when the caller knows it.

    Raises:
        ValueError: The file cannot be read or is not a check results file, or
            it holds anything but one finished part (``part``, when given).
    """

    try:
        document = CheckResultsV1.model_validate(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    except ValueError as error:
        raise ValueError(f"{path} is not a check results file: {error}") from error
    if len(document.parts) != 1:
        raise ValueError(
            f"{path} holds {len(document.parts)} parts, not one part's results."
        )
    (held,) = document.parts
    if part is not None and held.part != part:
        raise ValueError(f"{path} holds part {held.part!r}, not {part!r}.")
    if not held.finished:
        raise ValueError(
            f"{path}: part {held.part!r} is not finished, so its results are not "
            "the build's."
        )
    return held.part, held.run.policy_sha256


@dataclass(frozen=True)
class StageResult:
    """What one stage's call, or the call that decided it, recorded.

    Attributes:
        stage: The stage's name.
        decided: Whether the stage is decided. A stage called with
            ``decide_at`` is not, until that later stage's call.
        outcomes: Each entry's outcome, by entry id, in file order.
        blocking: The ids of the entries that block, or, on a stage not yet
            decided or a run that doesn't enforce, would block. Empty on a
            skipped run.
        verdicts: Each entry's result under its check's name, or, for an
            entry nothing evaluated, a failed result naming its status and
            reason, for the tool's own records. On a skipped run, each entry
            of the stage has a failed result whose ``gate_battery_status``
            detail is ``skipped``, and ``outcomes`` is empty.
        errors: For each entry whose evaluation raised, the error's type and
            message.
        also_decided: The waiting stages this call decided as well, in file
            order.
    """

    stage: str
    decided: bool
    outcomes: Mapping[str, GateOutcome]
    blocking: tuple[str, ...]
    verdicts: Mapping[str, GateResult]
    errors: Mapping[str, tuple[str, str]]
    also_decided: tuple[StageResult, ...] = ()


class StageBlockedError(GateBatteryBlockedError):
    """A stage's blocking outcome stopped the build.

    Raised once the finished results file is on disk. ``phase`` is the stage
    ``stopped_at`` names, or, on a ``report`` run
    (:meth:`CheckRun.report_block`), the stage it would name; ``report_path``
    is the results file's path.

    Attributes:
        stopped_at: The stage ``stopped_at`` names.
        results: Every stage the raising call decided, in file order.
        blocking: Every blocking outcome of the run, in file order.
    """

    def __init__(
        self,
        stopped_at: str,
        failures: Sequence[str],
        results_path: Path,
        *,
        results: Sequence[StageResult] = (),
        blocking: Sequence[GateOutcome] = (),
    ) -> None:
        self.phase = stopped_at
        self.stopped_at = stopped_at
        self.failures = tuple(failures)
        self.report_path = results_path
        self.blocking_gate_ids = tuple(outcome.entry.id for outcome in blocking)
        self.results = tuple(results)
        self.blocking = tuple(blocking)
        lines = "\n".join(f"  - {line}" for line in self.failures)
        RuntimeError.__init__(
            self,
            f"Checks stopped the build at stage {stopped_at!r} "
            f"(results: {results_path}):\n{lines}",
        )

    def message_at(self, stage: str, hint: str | None) -> str:
        """The message for a tool to exit with at ``stage``'s place: the
        stop's, followed by ``hint`` when ``stage`` itself blocked."""

        own_block = any(
            result.stage == stage and result.blocking for result in self.results
        )
        return f"{self}\n{hint}" if hint is not None and own_block else str(self)


def _verdict(outcome: GateOutcome) -> GateResult:
    """The outcome's result, or, for an entry nothing evaluated, a failed one
    that says why."""

    if outcome.result is not None:
        return outcome.result
    return GateResult(
        name=outcome.entry.gate,
        passed=False,
        failures=(f"{outcome.status.value}: {outcome.reason}",),
        details={"gate_battery_status": outcome.status.value},
    )


def _skipped_verdict(entry: GateSelectionSpec) -> GateResult:
    """The verdict a skipped run gives an entry of a stage it was called
    with: failed, naming the skip, so a tool that reads one verdict per entry
    never takes a skipped check as passed."""

    return GateResult(
        name=entry.gate,
        passed=False,
        failures=(SKIPPED_CHECK_LINE,),
        details={"gate_battery_status": "skipped"},
    )


def _evaluation_error(outcome: GateOutcome) -> tuple[str, str] | None:
    """The type and message of the error the entry's evaluation raised."""

    if outcome.result is None:
        return None
    error = outcome.result.details.get("evaluation_error")
    if not isinstance(error, Mapping):
        return None
    return (str(error.get("type", "")), str(error.get("message", "")))


@dataclass
class _Stage:
    """One stage a call or a carried file recorded."""

    name: str
    entry_ids: tuple[str, ...]
    decided: bool
    decided_at: str | None
    carried: bool = False


@dataclass
class _Closing:
    """A closed run's stage statuses, outcomes and stop."""

    status: dict[str, str] = field(default_factory=dict)
    decided_at: dict[str, str | None] = field(default_factory=dict)
    outcomes: dict[str, tuple[GateOutcome, ...]] = field(default_factory=dict)
    stopped_at: str | None = None


class CheckRun:
    """One part's open check run. Build it with :func:`open_check_run`.

    It is a context manager: :func:`run_stage` finds it, by its part, while
    its block runs.
    """

    def __init__(
        self,
        manifest: GatesManifest,
        part: str,
        *,
        release_id: str,
        registry: Mapping[str, GateBinding],
        results_path: Path,
        save_path: Path | None,
        release_candidate: bool,
        reduced_build: ReducedBuild | None,
        synthetic_smoke: bool,
        conditions: Mapping[str, bool] | None,
        waivers: Mapping[str, Sequence[str]] | None,
        mode: CheckGroupMode,
        checks_file: Mapping[str, object] | None = None,
    ) -> None:
        if mode not in CHECK_GROUP_MODES:
            raise ValueError(
                f"a check run's mode is one of {list(CHECK_GROUP_MODES)}, not {mode!r}."
            )
        foreign = [name for name in manifest.phases if name.split(".")[0] != part]
        if foreign:
            raise ValueError(
                f"the manifest given for part {part!r} holds stages of another "
                f"part: {foreign}."
            )
        self._manifest = manifest
        self._part = part
        self._results_path = Path(results_path)
        self._save_path = None if save_path is None else Path(save_path)
        self._mode: CheckGroupMode = mode
        self._release_candidate = bool(release_candidate)
        self._reduced_build = reduced_build
        self._synthetic_smoke = bool(synthetic_smoke)
        self._run = GateBatteryRun(
            manifest,
            release_id=release_id,
            report_path=self._results_path,
            release_candidate=release_candidate,
            registry=registry,
            synthetic_smoke=synthetic_smoke,
            conditions=conditions,
            waivers=waivers,
            reduced_build=reduced_build,
        )
        self._checks_file = (
            checks_file_record(manifest.country)
            if checks_file is None
            else dict(checks_file)
        )
        self._entries: dict[str, tuple[GateSelectionSpec, ...]] = {
            name: tuple(entry for entry in manifest.gates if entry.phase == name)
            for name in manifest.phases
        }
        self._stages: dict[str, _Stage] = {}
        # The stages a skipped run was called with: it records none of them,
        # but still refuses a second call of one.
        self._skipped_calls: set[str] = set()
        self._missing: list[str] = []
        self._lock = threading.RLock()
        self._closed: _Closing | None = None
        self._entered = False

    # -- what the run is ----------------------------------------------------

    @property
    def part(self) -> str:
        return self._part

    @property
    def manifest(self) -> GatesManifest:
        return self._manifest

    @property
    def results_path(self) -> Path:
        return self._results_path

    @property
    def mode(self) -> CheckGroupMode:
        """How the run's checks run: ``enforce`` stops at a blocking stage,
        ``report`` records every stage and goes on, ``skip`` evaluates
        nothing."""

        return self._mode

    @property
    def missing(self) -> tuple[str, ...]:
        """The earlier steps whose saved results did not reach this process."""

        return tuple(self._missing)

    @property
    def stopped_at(self) -> str | None:
        """The stage the run stopped at, once it has."""

        return None if self._closed is None else self._closed.stopped_at

    @property
    def closed(self) -> bool:
        """Whether the run has closed: finished, or stopped at a stage."""

        return self._closed is not None

    def outcome(self, entry_id: str) -> GateOutcome | None:
        """The entry's outcome on this run, evaluated here or carried in."""

        with self._lock:
            return self._run.stage_outcomes.get(entry_id)

    def size_dependence(self, entry_id: str) -> SizeDependence | None:
        """Why this run goes on past a measured failure of ``entry_id``, or
        ``None`` where it does not: the entry's ``size_dependent`` class and
        reason, on a reduced build
        (:meth:`~microcosm.build.gate_battery.GateBatteryRun.size_dependence`)."""

        return self._run.size_dependence(entry_id)

    # -- the open run, for run_stage to find ----------------------------------

    def __enter__(self) -> CheckRun:
        with _OPEN_LOCK:
            if self._part in _OPEN:
                raise RuntimeError(
                    f"a check run of part {self._part!r} is already open; only "
                    "one run of a part is open in a process."
                )
            if self._entered:
                raise RuntimeError("a check run is opened once.")
            _OPEN[self._part] = self
            self._entered = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        with _OPEN_LOCK:
            if _OPEN.get(self._part) is self:
                del _OPEN[self._part]

    # -- carrying earlier steps -------------------------------------------------

    def _carry(self, step: str, source: Path, missing_file_advice: str | None) -> None:
        """Hold the stages one earlier step process saved, or note the step."""

        if not source.is_file():
            note = f"the {step} step saved no check results"
            if missing_file_advice is not None:
                note = f"{note}: {missing_file_advice}"
            self._missing.append(note)
            return
        try:
            stages, outcomes = self._read_saved(source)
            self._run.carry_outcomes(outcomes)
        except ValueError as error:
            self._missing.append(f"the {step} step's check results: {error}")
            return
        for stage in stages:
            self._stages[stage.name] = stage

    def _read_saved(self, source: Path) -> tuple[list[_Stage], list[GateOutcome]]:
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
            document = CheckResultsV1.model_validate(payload)
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot read {source}: {error}") from error
        if len(document.parts) != 1 or document.country != self._manifest.country:
            raise ValueError(
                f"{source} is not one {self._manifest.country!r} part's results."
            )
        (saved,) = payload["parts"]
        own = self._part_header()
        if saved["part"] != self._part:
            raise ValueError(
                f"{source} holds part {saved['part']!r}, not {self._part!r}."
            )
        if saved["finished"]:
            raise ValueError(f"{source} is a finished part's results, not a step's.")
        if saved["checks_file"]["path"] != own["checks_file"]["path"]:
            raise ValueError(f"{source} was saved under another check file.")
        for key in (
            "policy_sha256",
            "conditions",
            "release_candidate",
            "reduced_build",
        ):
            if _canonical(saved["run"][key]) != _canonical(own["run"][key]):
                raise ValueError(f"{source} was saved with another run {key}.")
        stages: list[_Stage] = []
        outcomes: list[GateOutcome] = []
        for row in saved["stages"]:
            name = row["stage"]
            if name not in self._entries:
                raise ValueError(f"{source}: stage {name!r} is not one of the part's.")
            if name in self._stages or any(stage.name == name for stage in stages):
                raise ValueError(f"{source}: stage {name!r} is already held.")
            if row["status"] == "unreached":
                raise ValueError(f"{source}: a step saves no unreached stage.")
            entries = self._entries[name]
            if [outcome["entry"] for outcome in row["outcomes"]] != [
                entry.id for entry in entries
            ]:
                raise ValueError(
                    f"{source}: stage {name!r} does not hold exactly its entries."
                )
            for entry, outcome_row in zip(entries, row["outcomes"], strict=True):
                outcomes.append(self._outcome_from_row(entry, outcome_row, source))
            pending = row["status"] == "pending"
            stages.append(
                _Stage(
                    name=name,
                    entry_ids=tuple(entry.id for entry in entries),
                    decided=not pending,
                    decided_at=row["decided_at"],
                    carried=True,
                )
            )
        return stages, outcomes

    def _outcome_from_row(
        self, entry: GateSelectionSpec, row: Mapping[str, Any], source: Path
    ) -> GateOutcome:
        try:
            status = GateStatus(row["status"])
            if status is GateStatus.UNREACHED:
                raise ValueError("a step saves no unreached outcome")
            result = None
            if status in (GateStatus.PASSED, GateStatus.FAILED):
                result = GateResult(
                    name=entry.gate,
                    passed=status is GateStatus.PASSED,
                    failures=tuple(row["failures"]),
                    details=dict(row["details"]),
                )
            outcome = GateOutcome(
                entry=entry,
                status=status,
                result=result,
                reason=row["reason"],
                evidence_sha256=row["evidence_sha256"],
            )
        except ValueError as error:
            raise ValueError(
                f"{source}: the outcome of {entry.id!r}: {error}"
            ) from error
        rebuilt = self._outcome_row(outcome, blocking=False)
        if any(
            _canonical(rebuilt[key]) != _canonical(row[key]) for key in _OUTCOME_FIELDS
        ):
            raise ValueError(
                f"{source}: the outcome of {entry.id!r} does not rebuild exactly."
            )
        return outcome

    # -- running a stage ------------------------------------------------------------

    def run_stage(
        self,
        stage: str,
        evidence: object = None,
        *,
        decide_at: str | None = None,
        artifacts: Mapping[str, object] | None = None,
    ) -> StageResult:
        """Evaluate ``stage``'s entries on ``evidence``; see :func:`run_stage`."""

        def evaluate(entry_ids: tuple[str, ...]) -> None:
            if entry_ids:
                self._run.evaluate_entries(entry_ids, _context(evidence, artifacts))

        return self._take_stage(stage, decide_at, evaluate)

    def record_stage(self, stage: str, outcomes: Iterable[GateOutcome]) -> StageResult:
        """Record ``stage`` from outcomes another process evaluated, and
        decide it, as :meth:`run_stage` decides a stage it evaluates.

        The outcomes are exactly the stage's entries', each once; the run
        holds them as it holds a carried stage's
        (:meth:`~microcosm.build.gate_battery.GateBatteryRun.carry_outcomes`).

        Raises:
            ValueError: The outcomes are not the stage's entries', or as
                :meth:`run_stage` and
                :meth:`~microcosm.build.gate_battery.GateBatteryRun.carry_outcomes`
                raise.
        """

        recorded = tuple(outcomes)

        def carry(entry_ids: tuple[str, ...]) -> None:
            given = [outcome.entry.id for outcome in recorded]
            if sorted(given) != sorted(entry_ids):
                raise ValueError(
                    f"the outcomes recorded for stage {stage!r} name entries "
                    f"{sorted(given)}, not the stage's entries {sorted(entry_ids)}."
                )
            if recorded:
                self._run.carry_outcomes(recorded)

        return self._take_stage(stage, None, carry)

    def _take_stage(
        self,
        stage: str,
        decide_at: str | None,
        hold: Callable[[tuple[str, ...]], None],
    ) -> StageResult:
        """Hold ``stage``'s outcomes through ``hold`` and decide what it
        decides: the body :meth:`run_stage` and :meth:`record_stage` share."""

        with self._lock:
            if self._closed is not None:
                raise RuntimeError(
                    f"the {self._part!r} check run has closed; no stage may run."
                )
            order = self._manifest.phases
            if stage not in self._entries:
                raise ValueError(
                    f"stage {stage!r} is not declared for part {self._part!r}: "
                    f"{list(order)}."
                )
            if stage in self._stages or stage in self._skipped_calls:
                raise ValueError(
                    f"stage {stage!r} has already run on this {self._part!r} "
                    "run, here or in a step whose results it carries."
                )
            if decide_at is not None and (
                decide_at not in self._entries
                or order.index(decide_at) <= order.index(stage)
            ):
                raise ValueError(
                    f"decide_at {decide_at!r} is not a later stage of part "
                    f"{self._part!r} than {stage!r}."
                )
            if self._mode == "skip":
                self._skipped_calls.add(stage)
                return StageResult(
                    stage=stage,
                    decided=True,
                    outcomes=MappingProxyType({}),
                    blocking=(),
                    verdicts=MappingProxyType(
                        {
                            entry.id: _skipped_verdict(entry)
                            for entry in self._entries[stage]
                        }
                    ),
                    errors=MappingProxyType({}),
                )
            entry_ids = tuple(entry.id for entry in self._entries[stage])
            hold(entry_ids)
            self._stages[stage] = _Stage(
                name=stage,
                entry_ids=entry_ids,
                decided=decide_at is None,
                decided_at=decide_at,
            )
            if decide_at is not None:
                return self._result(stage)
            waiting = [
                name
                for name in order
                if name in self._stages
                and not self._stages[name].decided
                and self._stages[name].decided_at == stage
            ]
            for name in waiting:
                self._stages[name].decided = True
            decided = sorted([stage, *waiting], key=order.index)
            if self._mode == "enforce" and any(
                self._blocking(name) for name in decided
            ):
                self._close(stopping=stage)
                raise self._blocked_error(decided)
            others = tuple(self._result(name) for name in waiting)
            return self._result(stage, also_decided=others)

    # -- settings and outcomes ----------------------------------------------------

    def _blocking(self, stage: str) -> tuple[GateOutcome, ...]:
        return self._run.blocking_outcomes(self._held(stage))

    def _held(self, stage: str) -> tuple[GateOutcome, ...]:
        held = self._run.stage_outcomes
        return tuple(held[entry_id] for entry_id in self._stages[stage].entry_ids)

    def _result(
        self, stage: str, *, also_decided: tuple[StageResult, ...] = ()
    ) -> StageResult:
        outcomes = (
            self._closed.outcomes[stage]
            if self._closed is not None and stage in self._closed.outcomes
            else self._held(stage)
        )
        blocking = {
            outcome.entry.id for outcome in self._run.blocking_outcomes(outcomes)
        }
        errors = {
            outcome.entry.id: error
            for outcome in outcomes
            if (error := _evaluation_error(outcome)) is not None
        }
        return StageResult(
            stage=stage,
            decided=self._closed is not None
            or (stage in self._stages and self._stages[stage].decided),
            outcomes=MappingProxyType(
                {outcome.entry.id: outcome for outcome in outcomes}
            ),
            blocking=tuple(
                outcome.entry.id for outcome in outcomes if outcome.entry.id in blocking
            ),
            verdicts=MappingProxyType(
                {outcome.entry.id: _verdict(outcome) for outcome in outcomes}
            ),
            errors=MappingProxyType(errors),
            also_decided=also_decided,
        )

    def _absent_reason(self, stage: str) -> str:
        if self._missing:
            return (
                f"no outcome reached the process that decided stage {stage!r}: "
                + "; ".join(self._missing)
            )
        return f"no outcome: the build did not call stage {stage!r}"

    def blocking_results(self) -> tuple[StageResult, ...]:
        """The results of the decided stages this run recorded, evaluated here
        or carried in from earlier steps, whose outcomes block, in file order.

        A ``report`` step goes on past them, so a later step finds the
        failures of the steps before it here. Empty on a skipped run, which
        records nothing.
        """

        with self._lock:
            return tuple(
                self._result(name)
                for name in self._manifest.phases
                if name in self._stages
                and self._stages[name].decided
                and self._blocking(name)
            )

    def absent_evidence_lines(self, before: str) -> list[str]:
        """The entries of the stages before ``before`` that would block for
        absent evidence.

        Each has no outcome, applies on this run (no ``not_applicable``
        declaration and its condition true) and blocks as ``evidence_absent``
        under the run's settings, so there is none on a run that isn't a
        release candidate unless the entry declares ``evidence_absent_blocks``,
        and none on a skipped run.

        Raises:
            ValueError: ``before`` is not one of the part's stages.
        """

        with self._lock:
            order = self._manifest.phases
            if before not in self._entries:
                raise ValueError(
                    f"stage {before!r} is not declared for part {self._part!r}."
                )
            held = self._run.stage_outcomes
            lines: list[str] = []
            if self._mode == "skip":
                return lines
            for name in order[: order.index(before)]:
                for entry in self._entries[name]:
                    if entry.id in held:
                        continue
                    if _exemption(entry, self._run.conditions) is not None:
                        continue
                    absent = GateOutcome(
                        entry=entry,
                        status=GateStatus.EVIDENCE_ABSENT,
                        reason=self._absent_reason(name),
                    )
                    if self._run.blocking_outcomes((absent,)):
                        lines.append(
                            f"[{entry.id}] no outcome: the build reached stage "
                            f"{before!r} without running stage {name!r}"
                        )
            return lines

    # -- closing, saving and finishing ----------------------------------------------

    def _close(self, *, stopping: str | None) -> _Closing:
        """Decide every stage, find the stop and close the run.

        ``stopping`` is the stage whose call stops the run, or ``None`` when
        :meth:`finish` closes it.
        """

        closing = _Closing()
        order = self._manifest.phases
        conditions = self._run.conditions
        for name in order:
            stage = self._stages.get(name)
            if stage is not None:
                outcomes = self._held(name)
                closing.outcomes[name] = outcomes
                if stage.decided:
                    closing.decided_at[name] = stage.decided_at
                else:
                    # A waiting stage: the closing call decides it.
                    closing.decided_at[name] = stopping
                blocks = bool(self._run.blocking_outcomes(outcomes))
                closing.status[name] = "failed" if blocks else "passed"
            elif closing.stopped_at is None:
                outcomes = tuple(
                    GateOutcome(
                        entry=entry,
                        status=GateStatus.NOT_APPLICABLE,
                        reason=exemption,
                    )
                    if (exemption := _exemption(entry, conditions)) is not None
                    else GateOutcome(
                        entry=entry,
                        status=GateStatus.EVIDENCE_ABSENT,
                        reason=self._absent_reason(name),
                    )
                    for entry in self._entries[name]
                )
                closing.outcomes[name] = outcomes
                closing.decided_at[name] = stopping
                blocks = bool(self._run.blocking_outcomes(outcomes))
                closing.status[name] = "failed" if blocks else "passed"
            else:
                closing.outcomes[name] = tuple(
                    GateOutcome(
                        entry=entry,
                        status=GateStatus.NOT_APPLICABLE,
                        reason=exemption,
                    )
                    if (exemption := _exemption(entry, conditions)) is not None
                    else GateOutcome(
                        entry=entry,
                        status=GateStatus.UNREACHED,
                        reason=(
                            f"not reached: the run stopped at stage "
                            f"{closing.stopped_at!r} first"
                        ),
                    )
                    for entry in self._entries[name]
                )
                closing.decided_at[name] = None
                closing.status[name] = "unreached"
            if (
                self._mode == "enforce"
                and closing.stopped_at is None
                and closing.status[name] == "failed"
            ):
                closing.stopped_at = name
        self._closed = closing
        return closing

    def _blocked_error(self, decided: Iterable[str]) -> StageBlockedError:
        closing = self._closed
        assert closing is not None and closing.stopped_at is not None
        self._write(self._results_path, self._document(finished=True))
        return self._stop_error(closing.stopped_at, decided)

    def _stop_error(self, stopped_at: str, decided: Iterable[str]) -> StageBlockedError:
        """The stop at ``stopped_at``, with every failed stage's lines and
        blocking outcomes and the results of the ``decided`` stages."""

        closing = self._closed
        assert closing is not None
        failures: list[str] = []
        blocking: list[GateOutcome] = []
        for name in self._manifest.phases:
            if closing.status[name] != "failed":
                continue
            outcomes = closing.outcomes[name]
            stage_blocking = self._run.blocking_outcomes(outcomes)
            blocking.extend(stage_blocking)
            for outcome in outcomes:
                if outcome.result is not None:
                    failures.extend(
                        f"[{outcome.entry.id}] {line}"
                        for line in outcome.result.failures
                    )
            failures.extend(
                f"[{outcome.entry.id}] {outcome.reason}"
                for outcome in stage_blocking
                if outcome.status is GateStatus.EVIDENCE_ABSENT
            )
        return StageBlockedError(
            stopped_at,
            failures,
            self._results_path,
            results=tuple(self._result(name) for name in decided),
            blocking=blocking,
        )

    def save(self) -> dict[str, object] | None:
        """Write the stages this process recorded to ``save_path``, for the
        step processes after it, and return the document.

        A process that recorded no stage writes a file without stages, so the
        processes after it can tell it from a step that saved nothing. A
        skipped run writes nothing and returns ``None``: the process after it
        notes the step as one that saved nothing.

        Raises:
            RuntimeError: The run has no ``save_path``, or has closed.
        """

        with self._lock:
            if self._save_path is None:
                raise RuntimeError(f"the {self._part!r} check run saves nowhere.")
            if self._closed is not None:
                raise RuntimeError(
                    f"the {self._part!r} check run has closed; it saves nothing."
                )
            if self._mode == "skip":
                return None
            own = [
                name
                for name in self._manifest.phases
                if name in self._stages and not self._stages[name].carried
            ]
            stages = []
            for name in own:
                stage = self._stages[name]
                outcomes = self._held(name)
                blocking = {
                    outcome.entry.id
                    for outcome in self._run.blocking_outcomes(outcomes)
                }
                if not stage.decided:
                    stage_status = "pending"
                else:
                    stage_status = "failed" if blocking else "passed"
                stages.append(
                    self._stage_row(
                        name, stage_status, stage.decided_at, outcomes, blocking
                    )
                )
            document = self._wrap(finished=False, stopped_at=None, stages=stages)
            self._write(self._save_path, document)
            return document

    def finish(self) -> dict[str, object] | None:
        """Close the run, write the finished file and return it.

        Call it once, after the part's last stage and before the build writes
        what its checks guard. It does nothing, and returns ``None``, after a
        call has stopped the run. A skipped run writes its part finished,
        with no stages, and never raises.

        Raises:
            StageBlockedError: The run enforces, and a stage blocks when the
                run closes: a waiting or carried stage, or, on a release
                candidate, a stage no call made whose evidence is absent.
        """

        with self._lock:
            if self._closed is not None:
                if self._closed.stopped_at is not None:
                    return None
                raise RuntimeError(
                    f"the {self._part!r} check run has already finished."
                )
            if self._mode == "skip":
                self._closed = _Closing()
                document = self._wrap(finished=True, stopped_at=None, stages=[])
                self._write(self._results_path, document)
                return document
            waiting = [
                name
                for name in self._manifest.phases
                if name in self._stages and not self._stages[name].decided
            ]
            closing = self._close(stopping=None)
            if closing.stopped_at is not None:
                raise self._blocked_error(waiting)
            document = self._document(finished=True)
            self._write(self._results_path, document)
            return document

    def report_block(self) -> StageBlockedError | None:
        """The stop an enforcing run would have raised, on a finished
        ``report`` run: its first failed stage in file order, with every
        failed stage's lines and blocking outcomes. ``None`` when no stage
        failed, or on a run whose mode isn't ``report``. Nothing is written.

        Raises:
            RuntimeError: The run is not closed.
        """

        with self._lock:
            closing = self._closed
            if closing is None:
                raise RuntimeError(
                    f"the {self._part!r} check run is not closed; finish it first."
                )
            if self._mode != "report":
                return None
            failed = [
                name
                for name in self._manifest.phases
                if closing.status.get(name) == "failed"
            ]
            if not failed:
                return None
            return self._stop_error(failed[0], failed)

    # -- the results file ------------------------------------------------------------

    def _part_header(self) -> dict[str, Any]:
        return {
            "part": self._part,
            "checks_file": dict(self._checks_file),
            "run": {
                "release_candidate": self._release_candidate,
                "reduced_build": (
                    None
                    if self._reduced_build is None
                    else self._reduced_build.to_payload()
                ),
                "synthetic_smoke": self._synthetic_smoke,
                "mode": self._mode,
                "conditions": dict(self._run.conditions),
                "waivers": {
                    entry_id: list(flags)
                    for entry_id, flags in self._run.waivers.items()
                },
                "policy_sha256": self._run.policy_sha256,
            },
        }

    def _outcome_row(self, outcome: GateOutcome, *, blocking: bool) -> dict[str, Any]:
        result = outcome.result
        return {
            "entry": outcome.entry.id,
            "check": outcome.entry.gate,
            "criticality": outcome.entry.criticality,
            "status": outcome.status.value,
            "blocking": blocking,
            "waived": (
                outcome.entry.id in self._run.waivers and _measured_failure(outcome)
            ),
            "reduced_build_record": reduced_build_record(
                outcome, reduced_build=self._reduced_build
            ),
            "reason": outcome.reason,
            "failures": []
            if result is None
            else [str(line) for line in result.failures],
            "details": {} if result is None else _json_safe(dict(result.details)),
            "evidence_sha256": outcome.evidence_sha256,
        }

    def _stage_row(
        self,
        name: str,
        stage_status: str,
        decided_at: str | None,
        outcomes: Sequence[GateOutcome],
        blocking: set[str],
    ) -> dict[str, Any]:
        return {
            "stage": name,
            "status": stage_status,
            "decided_at": decided_at,
            "outcomes": [
                self._outcome_row(outcome, blocking=outcome.entry.id in blocking)
                for outcome in outcomes
            ],
        }

    def _document(self, *, finished: bool) -> dict[str, object]:
        closing = self._closed
        assert closing is not None
        stages = []
        for name in self._manifest.phases:
            outcomes = closing.outcomes[name]
            blocking = (
                set()
                if closing.status[name] == "unreached"
                else {
                    outcome.entry.id
                    for outcome in self._run.blocking_outcomes(outcomes)
                }
            )
            stages.append(
                self._stage_row(
                    name,
                    closing.status[name],
                    closing.decided_at[name],
                    outcomes,
                    blocking,
                )
            )
        return self._wrap(
            finished=finished, stopped_at=closing.stopped_at, stages=stages
        )

    def _wrap(
        self,
        *,
        finished: bool,
        stopped_at: str | None,
        stages: list[dict[str, Any]],
    ) -> dict[str, object]:
        document: dict[str, object] = {
            "schema_version": CHECK_RESULTS_SCHEMA_VERSION,
            "kind": CHECK_RESULTS_KIND,
            "country": self._manifest.country,
            "parts": [
                {
                    **self._part_header(),
                    "finished": finished,
                    "stopped_at": stopped_at,
                    "stages": stages,
                }
            ],
        }
        # The file is checked against its schema before it is written.
        CheckResultsV1.model_validate(document)
        return document

    @staticmethod
    def _write(target: Path, document: Mapping[str, object]) -> None:
        _atomic_write_json(target, document)


def _context(
    evidence: object, artifacts: Mapping[str, object] | None
) -> EvidenceContext:
    extra = dict(artifacts or {})
    if isinstance(evidence, EvidenceContext):
        if not extra:
            return evidence
        return EvidenceContext(
            frame=evidence.frame,
            artifacts={**evidence.artifacts, **extra},
            spec=evidence.spec,
        )
    return EvidenceContext(frame=evidence, artifacts=extra)  # type: ignore[arg-type]


def open_check_run(
    manifest: GatesManifest,
    part: str,
    *,
    release_id: str,
    results_path: Path | str,
    release_candidate: bool,
    registry: Mapping[str, GateBinding] | None = None,
    save_path: Path | str | None = None,
    carry_from: Iterable[tuple[str, Path | str]] = (),
    missing_file_advice: str | None = None,
    discard: Iterable[Path | str] = (),
    tool: Mapping[str, Any] | None = None,
    reduced_build: ReducedBuild | None = None,
    synthetic_smoke: bool = False,
    conditions: Mapping[str, bool] | None = None,
    waivers: Mapping[str, Sequence[str]] | None = None,
    mode: CheckGroupMode = "enforce",
    checks_file: Mapping[str, object] | None = None,
) -> CheckRun:
    """Open the check run of one part of a country's ``checks.json``.

    Args:
        manifest: The part's manifest (``part_manifest``), as the run
            evaluates it; it is not narrowed again.
        part: The part's name; every stage of ``manifest`` belongs to it.
        release_id: The build the results describe.
        results_path: Where the finished file is written. Any earlier file
            there is removed now, so a run that stops before it writes cannot
            leave an earlier file looking like its own.
        release_candidate: Whether the build may ship. A release candidate
            cannot excuse absent evidence.
        registry: The bindings of the part's checks, for a test that brings
            its own; by default ``check_bindings(manifest.country,
            checks=<the part's check names>, tool=tool)``.
        save_path: Where :meth:`CheckRun.save` writes this step process's
            stages, for a tool whose steps run as separate processes. Any
            earlier file there is removed now, so a step that runs again and
            stops leaves none that reads as this run's.
        carry_from: ``(step, path)`` pairs, in run order: the file each
            earlier step process of the part saved. A file that is missing,
            unreadable, or saved under another part, check file, entry policy,
            set of conditions, release-candidate status or reduction is noted
            with its step's name instead, and its entries have no outcome
            here. A saved step's mode is not compared. A skipped run reads
            none of them.
        missing_file_advice: What to do about a step that saved no file, as
            its tool's steps run; the note of such a step ends with it.
        discard: Files that steps after this one saved on an earlier run,
            removed now: what they hold came from this step's earlier result.
        tool: The namespace a US ``tool:`` check reference resolves against.
        reduced_build: The run's reduction, for a run on fewer households
            than a full build.
        synthetic_smoke: A synthetic smoke build, never a release candidate.
        conditions: The run's value of each condition the part's entries
            apply under, exactly those.
        waivers: The entries the run waives, each with the options that
            waive it; each must be declared ``waivable``.
        mode: How the run's checks run, recorded as the part's
            ``run.mode``: ``enforce`` stops at a stage that blocks;
            ``report`` records every stage without stopping (a dry run, an
            evidence build, or a build run with ``--checks report``);
            ``skip`` evaluates nothing, saves and carries nothing, and
            finishes the part with no stages (``--checks skip``).
        checks_file: The check file ``manifest`` was read from, as the
            results record it (:func:`checks_file_record`'s ``path``,
            ``sha256`` and ``version``), for a caller that holds the file's
            document and digest itself; by default the country's packaged
            file.

    Raises:
        ValueError: As :class:`~microcosm.build.gate_battery.GateBatteryRun`
            and ``check_bindings`` raise, the manifest holds a stage of
            another part, or ``mode`` is not one of ``CHECK_GROUP_MODES``.
    """

    if registry is None:
        from microcosm.build.check_registry import check_bindings

        registry = check_bindings(
            manifest.country,
            checks=sorted({entry.gate for entry in manifest.gates}),
            tool=tool,
        )
    run = CheckRun(
        manifest,
        part,
        release_id=release_id,
        registry=registry,
        results_path=Path(results_path),
        save_path=None if save_path is None else Path(save_path),
        release_candidate=release_candidate,
        reduced_build=reduced_build,
        synthetic_smoke=synthetic_smoke,
        conditions=conditions,
        waivers=waivers,
        mode=mode,
        checks_file=checks_file,
    )
    run.results_path.unlink(missing_ok=True)
    if save_path is not None:
        Path(save_path).unlink(missing_ok=True)
    for stale in discard:
        Path(stale).unlink(missing_ok=True)
    if mode == "skip":
        return run
    for step, source in carry_from:
        run._carry(str(step), Path(source), missing_file_advice)
    return run


_OPEN_LOCK = threading.Lock()
_OPEN: dict[str, CheckRun] = {}


def run_stage(
    stage: str,
    evidence: object = None,
    *,
    decide_at: str | None = None,
    **artifacts: object,
) -> StageResult:
    """Evaluate every entry of ``stage`` in the open run of its part.

    ``stage`` is ``part.step``; the run is the one :func:`open_check_run`
    opened for that part, while its block runs. ``evidence`` is the stage's
    frame or an :class:`~microcosm.build.gate_battery.EvidenceContext`;
    ``artifacts`` are added to it. A stage with no entry evaluates nothing.

    With ``decide_at`` unset, the call decides the stage and every waiting
    stage that names it. With ``decide_at`` set to a later stage of the same
    part, the stage waits (``pending``) until that stage's call decides it.
    When a decided stage blocks and the run enforces, the call decides every
    other waiting stage, closes the run, writes the finished file and raises.
    On a skipped run the call evaluates and records nothing.

    Returns:
        The stage's :class:`StageResult`.

    Raises:
        StageBlockedError: A stage the call decided blocks, or closing the run
            finds an earlier stage that blocks.
        RuntimeError: No run of the stage's part is open, or it has closed.
        ValueError: The part declares no such stage, the stage has already
            run or been carried in, ``decide_at`` is not a later stage of the
            same part, or as
            :meth:`~microcosm.build.gate_battery.GateBatteryRun.evaluate_entries`
            raises.
    """

    part = stage.split(".")[0]
    with _OPEN_LOCK:
        run = _OPEN.get(part)
    if run is None:
        raise RuntimeError(
            f"no check run of part {part!r} is open: stage {stage!r} runs only "
            "inside its tool's open run (open_check_run)."
        )
    return run.run_stage(stage, evidence, decide_at=decide_at, artifacts=artifacts)


def current_check_run(part: str) -> CheckRun:
    """The open check run of ``part``, for a tool that finishes or saves it
    deep inside its steps.

    Raises:
        RuntimeError: No run of ``part`` is open.
    """

    with _OPEN_LOCK:
        run = _OPEN.get(part)
    if run is None:
        raise RuntimeError(f"no check run of part {part!r} is open (open_check_run).")
    return run

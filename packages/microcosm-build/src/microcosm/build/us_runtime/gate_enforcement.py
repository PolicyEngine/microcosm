"""The shared gate battery deciding a US build tool's gates (microcosm#1585 item 11).

PR 2 ran ``us/checks.json`` in shadow beside each US tool's own gates
(:mod:`microcosm.build.us_runtime.gate_shadow`). PR 3 makes the battery decide:
each gate site evaluates its declared entry through one
:class:`~microcosm.build.gate_battery.GateBatteryRun` per part of the check
file (one per tool: ``base``, ``pool``, ``national``, ``local``), and
stops the build only when the battery's rule blocks, under the run's posture,
conditions and waivers. Moving an entry between ``release_blocking`` and
``diagnostic`` in the check file is then the whole switch.

:class:`USGateEnforcement` holds one part's run and offers three things:

- **A stage gate** (:meth:`USGateEnforcement.gate`). It evaluates entries
  where today's gate ran. When an outcome blocks, it records every earlier
  phase, then the phase as stopped there: the blocking entry is named
  ``blocked_by`` and the phase's entries that never ran are ``unreached``.
  It writes the report, then raises
  :class:`~microcosm.build.gate_battery.GateBatteryBlockedError`.
- **A batched gate** (:meth:`USGateEnforcement.evaluate`, then
  :meth:`USGateEnforcement.close_phase`). It evaluates without stopping and
  blocks at the end of the phase, through ``record_phase`` and ``enforce``.
- **A batched stage** (:meth:`USGateEnforcement.evaluate`, then
  :meth:`USGateEnforcement.enforce_stage`). A stage that gathers its sites'
  verdicts before it stops, in a phase a later stage goes on with, evaluates
  them without stopping, then blocks on them as a stage gate would have.
- **The carry between processes**. A tool whose stages run as separate
  processes saves each stage's outcomes (:meth:`USGateEnforcement.save_outcomes`)
  in the format a phase payload carries them in, with the run's
  release-candidate and reduction settings. Every later process with the
  same settings loads them (:meth:`USGateEnforcement.load_outcomes`), so the
  one that stops or finishes the build records each phase whole. The run
  holds each loaded outcome as its own stage's
  (:meth:`~microcosm.build.gate_battery.GateBatteryRun.carry_outcomes`), so
  the report shows it with the status its stage recorded, even when a later
  process stops the build in an earlier phase.

A phase is recorded once every applicable entry in it has an outcome. An
applicable entry with none when its phase closes is ``evidence_absent``,
which blocks a release candidate: its site did not run, or a process that
may have run it saved no outcomes. That holds in a stopped phase too, unless
every earlier process's outcomes reached this one: only then are the
entries without an outcome the ones never reached.

A tool arms its run for its gate sites with :func:`active_gate_enforcement`,
and each site finds it with :func:`current_gate_enforcement`. A site with no
armed run raises, so no gate goes unevaluated without notice. A run built
with ``enforcing=False`` (a dry run) evaluates and records every phase and
never blocks: its report says what would have blocked.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from microcosm.build.country_spec import (
    GateSelectionSpec,
    GatesManifest,
    SizeDependence,
    load_gates_manifest,
)

# The battery's private rules for an entry a run's conditions exempt and for
# a phase payload's outcome row are used as they are, so the carry between
# processes cannot drift from them.
from microcosm.build.gate_battery import (
    BlockingMode,
    EvidenceContext,
    GateBatteryRun,
    GateBinding,
    GateOutcome,
    GatePhaseReport,
    GateStatus,
    ReducedBuild,
    _exemption,
    _outcome_record,
    assemble_phase_report,
    part_manifest,
)
from microcosm.build.gates import GateResult

__all__ = [
    "GATE_BATTERY_DIRECTORY",
    "GATE_BATTERY_ENFORCEMENT_PRODUCER",
    "GATE_BATTERY_OUTCOMES_SCHEMA_VERSION",
    "GATE_BATTERY_OUTCOMES_SUFFIX",
    "GATE_BATTERY_REPORT_SUFFIX",
    "USGateEnforcement",
    "active_gate_enforcement",
    "current_gate_enforcement",
    "gate_battery_report_name",
    "gate_battery_report_path",
    "stage_outcomes_path",
    "us_part_digests",
    "us_part_manifest",
]

GATE_BATTERY_ENFORCEMENT_PRODUCER = "microcosm.build.us_runtime.gate_enforcement"
#: The directory a tool writes its battery report into, beside its outputs,
#: and its stage processes' saved outcomes into, beside their checkpoints.
GATE_BATTERY_DIRECTORY = "gate_battery"
#: ``us_<part><suffix>``: the part's battery report.
GATE_BATTERY_REPORT_SUFFIX = ".gate_battery_report.json"
#: ``<stage><suffix>``: the outcomes one stage process evaluated.
GATE_BATTERY_OUTCOMES_SUFFIX = ".outcomes.json"
#: Schema 2 records the saving run's ``release_candidate`` and
#: ``reduced_build``, which decide whether an outcome blocks; schema 1 did
#: not, so a file of schema 1 is refused, not read.
GATE_BATTERY_OUTCOMES_SCHEMA_VERSION = 2
_OUTCOMES_KIND = "us_gate_battery_stage_outcomes"


def _plain_name(value: str, what: str) -> str:
    if not isinstance(value, str) or not value.replace("_", "").isalnum():
        raise ValueError(f"{what} must be a plain identifier, got {value!r}.")
    return value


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


def gate_battery_report_name(part: str) -> str:
    """The file name of ``part``'s battery report:
    ``us_<part>.gate_battery_report.json``."""

    return f"us_{_plain_name(part, 'part')}{GATE_BATTERY_REPORT_SUFFIX}"


def gate_battery_report_path(directory: Path | str, part: str) -> Path:
    """The part's battery report under ``directory``:
    ``<directory>/gate_battery/us_<part>.gate_battery_report.json``."""

    return Path(directory) / GATE_BATTERY_DIRECTORY / gate_battery_report_name(part)


def stage_outcomes_path(directory: Path | str, stage: str) -> Path:
    """Where one stage process saves its outcomes under ``directory``:
    ``<directory>/gate_battery/<stage>.outcomes.json``."""

    return (
        Path(directory)
        / GATE_BATTERY_DIRECTORY
        / f"{_plain_name(stage, 'stage')}{GATE_BATTERY_OUTCOMES_SUFFIX}"
    )


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class USGateEnforcement:
    """One part's battery, deciding the part's gates.

    Build it with the run's posture, conditions and waivers, arm it for the
    gate sites (:func:`active_gate_enforcement`), evaluate each site's entries
    where today's gate ran (:meth:`gate`, or :meth:`evaluate` and then
    :meth:`close_phase` or :meth:`enforce_stage` for a batch), and
    :meth:`finish` once the last gate has run and before anything the gates
    guard is written.

    Each entry is evaluated once on a run: here, or in an earlier stage
    process whose outcomes this one loaded. The part's
    :class:`~microcosm.build.gate_battery.GateBatteryRun` holds both kinds
    (``run.stage_outcomes``), and the phases are assembled from what it
    holds.

    Args:
        gates: The part's manifest (:func:`us_part_manifest`).
        part: The part's name (``base``, ``pool``, ``national`` or
            ``local``), written into saved outcomes.
        release_id: The build the report describes.
        report_path: Where the battery writes its report.
        registry: The part's bindings.
        release_candidate: Whether the build may ship. A release candidate
            cannot excuse absent evidence.
        conditions: The run's value of each condition the part's entries
            apply under (``applies_when``), exactly those.
        waivers: The entries the run waives, each with the flags that waive
            it; each must be declared ``waivable``. A waived entry's measured
            failure is recorded ``failed`` and does not block.
        synthetic_smoke: A synthetic smoke build, never a release candidate.
        enforcing: ``False`` for a run that records every phase without
            blocking (a dry run).
        reduced_build: The run's reduction when it holds fewer households
            than a full build (a sample build), or ``None``; never on a
            release candidate. A measured failure of an entry declaring
            ``size_dependent`` is then recorded and does not block.
    """

    def __init__(
        self,
        gates: GatesManifest,
        *,
        part: str,
        release_id: str,
        report_path: Path | str,
        registry: Mapping[str, GateBinding],
        release_candidate: bool,
        conditions: Mapping[str, bool] | None = None,
        waivers: Mapping[str, Sequence[str]] | None = None,
        synthetic_smoke: bool = False,
        enforcing: bool = True,
        reduced_build: ReducedBuild | None = None,
    ) -> None:
        self._part = _plain_name(part, "part")
        self._gates = gates
        self._declared: dict[str, GateSelectionSpec] = {
            entry.id: entry for entry in gates.gates
        }
        self._release_candidate = bool(release_candidate)
        self._synthetic_smoke = bool(synthetic_smoke)
        self._enforcing = bool(enforcing)
        self._run = GateBatteryRun(
            gates,
            release_id=release_id,
            report_path=report_path,
            release_candidate=release_candidate,
            registry=registry,
            synthetic_smoke=synthetic_smoke,
            conditions=conditions,
            waivers=waivers,
            reduced_build=reduced_build,
        )
        self._lock = threading.RLock()
        # The entries evaluated in this process, in order: what it saves. The
        # run holds their outcomes, and the loaded ones, in run.stage_outcomes.
        self._evaluated: list[str] = []
        # Processes that may have evaluated entries and whose outcomes did not
        # reach this one.
        self._missing: list[str] = []
        self._finished = False

    # -- what the run is ----------------------------------------------------

    @property
    def part(self) -> str:
        return self._part

    @property
    def gates(self) -> GatesManifest:
        return self._gates

    @property
    def run(self) -> GateBatteryRun:
        return self._run

    @property
    def report_path(self) -> Path:
        return self._run.report_path

    @property
    def release_candidate(self) -> bool:
        return self._release_candidate

    @property
    def reduced_build(self) -> ReducedBuild | None:
        """The run's reduction, or ``None`` for a full-size run."""

        return self._run.reduced_build

    def size_dependence(self, entry_id: str) -> SizeDependence | None:
        """Why this run lets a failure of ``entry_id`` through, or ``None``
        where it blocks (:meth:`GateBatteryRun.size_dependence`)."""

        return self._run.size_dependence(entry_id)

    @property
    def enforcing(self) -> bool:
        return self._enforcing

    @property
    def blocked_at_phase(self) -> str | None:
        return self._run.blocked_at_phase

    @property
    def missing_outcomes(self) -> tuple[str, ...]:
        """The processes noted as having saved no outcomes here."""

        return tuple(self._missing)

    def declares(self, entry_id: str) -> bool:
        return entry_id in self._declared

    def outcome(self, entry_id: str) -> GateOutcome | None:
        """The entry's outcome on this run, evaluated here or loaded."""

        with self._lock:
            return self._run.stage_outcomes.get(entry_id)

    def clear_report(self) -> None:
        """Remove an earlier run's report at this run's path.

        A tool calls it when a run starts, so a run that stops before its
        battery writes cannot leave an earlier report looking like its own.
        """

        self._run.report_path.unlink(missing_ok=True)

    # -- evaluating ---------------------------------------------------------

    def gate(
        self, entry_ids: Sequence[str], context: EvidenceContext
    ) -> tuple[GateOutcome, ...]:
        """Evaluate ``entry_ids`` at their stage and block there if the rule says.

        Every entry named is evaluated before any blocks, so a site that
        evaluates two entries together records both. When an outcome blocks
        and the run enforces, the run records each earlier phase whole, then
        this phase stopped at the first blocking entry named here, writes the
        report and raises.

        Returns:
            One outcome per id, in the order given, when nothing blocks.

        Raises:
            GateBatteryBlockedError: An outcome blocks under the run's
                posture, conditions and waivers; or closing an earlier phase
                blocks first.
            ValueError: An entry already has an outcome on this run, its
                phase is already recorded, or as
                :meth:`~microcosm.build.gate_battery.GateBatteryRun.evaluate_entries`
                raises.
        """

        with self._lock:
            outcomes = self._evaluate(entry_ids, context)
            self._enforce_stage(outcomes)
            return outcomes

    def evaluate(
        self, entry_ids: Sequence[str], context: EvidenceContext
    ) -> tuple[GateOutcome, ...]:
        """Evaluate ``entry_ids`` without blocking: the batched path.

        The phase blocks when :meth:`close_phase` records it, as a batch of
        checks at a phase's end does, or the stage blocks when
        :meth:`enforce_stage` is given the outcomes.
        """

        with self._lock:
            return self._evaluate(entry_ids, context)

    def enforce_stage(self, outcomes: Sequence[GateOutcome]) -> None:
        """Block on outcomes :meth:`evaluate` returned, as :meth:`gate` would have.

        For a stage that gathers its sites' verdicts before it stops, in a
        phase that a later stage goes on with, so the phase cannot close
        here. When one of ``outcomes`` blocks and the run enforces, the run
        records each earlier phase whole, then this phase stopped at the
        first blocking outcome given, writes the report and raises. When none
        blocks, nothing is recorded.

        Raises:
            GateBatteryBlockedError: An outcome blocks under the run's
                posture, conditions and waivers; or closing an earlier phase
                blocks first.
            ValueError: An outcome is not the one this run holds for its
                entry.
            RuntimeError: The run has finished.
        """

        with self._lock:
            if self._finished:
                raise RuntimeError(
                    f"the {self._part!r} gate battery has finished; no stage may block."
                )
            outcomes = tuple(outcomes)
            held = self._run.stage_outcomes
            foreign = sorted(
                outcome.entry.id
                for outcome in outcomes
                if held.get(outcome.entry.id) is not outcome
            )
            if foreign:
                raise ValueError(
                    f"{foreign} are not the outcomes this {self._part!r} run "
                    "holds for those entries."
                )
            self._enforce_stage(outcomes)

    def _enforce_stage(self, outcomes: Sequence[GateOutcome]) -> None:
        if self._enforcing:
            blocking = self._run.blocking_outcomes(outcomes)
            if blocking:
                self._block(blocking[0])

    def _evaluate(
        self, entry_ids: Sequence[str], context: EvidenceContext
    ) -> tuple[GateOutcome, ...]:
        if self._finished:
            raise RuntimeError(
                f"the {self._part!r} gate battery has finished; no gate may run."
            )
        if isinstance(entry_ids, str):
            raise TypeError(
                "entry_ids must be a sequence of entry ids, not one string."
            )
        requested = tuple(entry_ids)
        known = sorted(set(requested) & set(self._run.stage_outcomes))
        if known:
            raise ValueError(
                f"{known} already have an outcome on this {self._part!r} run, "
                "evaluated here or loaded from an earlier stage process; each "
                "entry is evaluated once."
            )
        outcomes = self._run.evaluate_entries(requested, context)
        self._evaluated.extend(outcome.entry.id for outcome in outcomes)
        return outcomes

    # -- recording and blocking ---------------------------------------------

    def _absent_reason(self, phase: str) -> str:
        if self._missing:
            return (
                f"no outcome reached the process that recorded phase {phase!r}: "
                + "; ".join(self._missing)
            )
        return (
            f"no outcome: the build recorded phase {phase!r} without "
            "evaluating this entry at its site"
        )

    def _assemble(
        self, phase: str, *, blocked_by: str | None = None
    ) -> GatePhaseReport:
        """``phase``'s report from the outcomes the run holds.

        An applicable entry without an outcome is ``unreached`` when the
        phase stopped at ``blocked_by`` and every earlier process's outcomes
        reached this one; otherwise it is ``evidence_absent``.
        """

        outcomes: list[GateOutcome] = []
        unreached: list[str] = []
        conditions = self._run.conditions
        held = self._run.stage_outcomes
        for entry in self._gates.gates:
            if entry.phase != phase:
                continue
            outcome = held.get(entry.id)
            if outcome is not None:
                outcomes.append(outcome)
            elif _exemption(entry, conditions) is not None:
                # The assembly gives it its reviewed reason.
                continue
            elif blocked_by is not None and not self._missing:
                unreached.append(entry.id)
            else:
                outcomes.append(
                    GateOutcome(
                        entry=entry,
                        status=GateStatus.EVIDENCE_ABSENT,
                        reason=self._absent_reason(phase),
                    )
                )
        return assemble_phase_report(
            self._gates,
            phase,
            outcomes,
            blocked_by=blocked_by,
            unreached=unreached,
            release_candidate=(
                self._release_candidate if blocked_by is not None else None
            ),
            synthetic_smoke=self._synthetic_smoke,
            conditions=conditions,
            waived=tuple(self._run.waivers),
            reduced_build=self._run.reduced_build,
        )

    def _record(self, phase: str) -> None:
        """Record ``phase`` whole and, when enforcing, block on it."""

        self._run.record_phase(self._assemble(phase))
        if self._enforcing:
            self._run.enforce(phase, mode=BlockingMode.BLOCKS_ARTIFACT)

    def _block(self, blocker: GateOutcome) -> None:
        phase = blocker.entry.phase
        for earlier in self._gates.phases[: self._gates.phases.index(phase)]:
            if earlier not in self._run.phases_evaluated:
                self._record(earlier)
        self._run.record_phase(self._assemble(phase, blocked_by=blocker.entry.id))
        self._run.enforce(phase, mode=BlockingMode.BLOCKS_ARTIFACT)
        raise AssertionError(
            f"entry {blocker.entry.id!r} blocks, but enforcing phase {phase!r} "
            "did not raise."
        )

    def close_phase(self, phase: str) -> None:
        """Record every phase through ``phase`` not yet recorded, in order.

        Each is recorded whole: an applicable entry without an outcome is
        ``evidence_absent``. When the run enforces, each recorded phase is
        enforced before the next is recorded, so the first that blocks
        raises.

        Raises:
            GateBatteryBlockedError: A recorded phase blocks.
            ValueError: ``phase`` is not one of the part's stages.
        """

        with self._lock:
            if phase not in self._gates.phases:
                raise ValueError(
                    f"phase {phase!r} is not in the declared order "
                    f"{list(self._gates.phases)}."
                )
            through = self._gates.phases.index(phase)
            for name in self._gates.phases[: through + 1]:
                if name not in self._run.phases_evaluated:
                    self._record(name)

    def finish(self) -> dict[str, object]:
        """Record every phase not yet recorded, write the report, and return it.

        Call it once, after the part's last gate and before the build writes
        what its gates guard.

        Raises:
            GateBatteryBlockedError: A phase blocks when it is recorded.
        """

        with self._lock:
            if self._finished:
                raise RuntimeError(
                    f"the {self._part!r} gate battery has already finished."
                )
            self._finished = True
            self.close_phase(self._gates.phases[-1])
            return self._run.report_payload()

    # -- the carry between stage processes -----------------------------------

    def save_outcomes(self, path: Path | str) -> None:
        """Write the outcomes evaluated in this process for a later process.

        A stage process saves before it marks its stage complete, so every
        completed stage has its outcomes on disk. The file is bound to the
        part (its ``scope`` field), its manifest digest and the run's
        ``release_candidate`` and ``reduced_build``, which decide whether an
        outcome blocks; each outcome is a phase payload's row
        (``gate_phase_report_payload``).
        """

        with self._lock:
            payload = {
                "kind": _OUTCOMES_KIND,
                "schema_version": GATE_BATTERY_OUTCOMES_SCHEMA_VERSION,
                "producer": GATE_BATTERY_ENFORCEMENT_PRODUCER,
                "scope": self._part,
                "gates_manifest_sha256": self._run.gates_manifest_sha256,
                **self._saved_settings(),
                "outcomes": [
                    _outcome_record(self._run.stage_outcomes[entry_id])
                    for entry_id in self._evaluated
                ],
            }
        _atomic_write_json(Path(path), payload)

    def _saved_settings(self) -> dict[str, object]:
        """The run settings a saved outcomes file records, both always."""

        reduced_build = self._run.reduced_build
        return {
            "release_candidate": self._release_candidate,
            "reduced_build": (
                reduced_build.to_payload() if reduced_build is not None else None
            ),
        }

    def load_outcomes(self, path: Path | str) -> tuple[GateOutcome, ...]:
        """Add the outcomes an earlier stage process saved.

        The file's form is checked here: its kind and schema, its part and
        manifest digest, the release-candidate and reduction settings of the
        run that saved it, each row rebuilding exactly, and no entry twice. The
        run then holds the outcomes as its own stage's
        (:meth:`~microcosm.build.gate_battery.GateBatteryRun.carry_outcomes`),
        which checks what belongs to the run, so its report shows each one
        with the status its stage recorded even if the build stops in an
        earlier phase. The whole file is checked before any outcome is added.

        Raises:
            ValueError: The file cannot be read, is not this part's saved
                outcomes of schema 2 under this manifest, was saved by a run
                with other release-candidate or reduction settings, holds an
                outcome that does not rebuild exactly, an unreached one or one
                entry twice, or the run refuses to carry its outcomes in: one
                for an entry that already has an outcome or whose phase is
                recorded, or one that disagrees with the run's conditions.
        """

        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot read gate outcomes {source}: {error}") from error
        if (
            not isinstance(payload, Mapping)
            or payload.get("kind") != _OUTCOMES_KIND
            or payload.get("schema_version") != GATE_BATTERY_OUTCOMES_SCHEMA_VERSION
        ):
            raise ValueError(
                f"{source} is not a {_OUTCOMES_KIND!r} file of schema "
                f"{GATE_BATTERY_OUTCOMES_SCHEMA_VERSION}; start a new checkpoint "
                "directory."
            )
        if payload.get("scope") != self._part:
            raise ValueError(
                f"{source} holds outcomes of part {payload.get('scope')!r}, "
                f"not {self._part!r}."
            )
        if payload.get("gates_manifest_sha256") != self._run.gates_manifest_sha256:
            raise ValueError(
                f"{source} was saved under another {self._part!r} gate "
                "manifest; start a new checkpoint directory."
            )
        expected = self._saved_settings()
        saved = {key: payload.get(key) for key in expected if key in payload}
        # Compared as JSON text, so a 1 is not taken for true or a 1000.0 for
        # a cap of 1000.
        if _canonical(saved) != _canonical(expected):
            raise ValueError(
                f"{source} was saved by a run with other release-candidate or "
                f"reduction settings ({_canonical(saved)}, not "
                f"{_canonical(expected)}); start a new checkpoint directory."
            )
        rows = payload.get("outcomes")
        if not isinstance(rows, list):
            raise ValueError(f"{source}: outcomes must be a list.")
        with self._lock:
            loaded = tuple(self._outcome_from_row(row, source) for row in rows)
            ids = [outcome.entry.id for outcome in loaded]
            repeated = sorted({entry_id for entry_id in ids if ids.count(entry_id) > 1})
            if repeated:
                raise ValueError(f"{source} holds {repeated} more than once.")
            try:
                return self._run.carry_outcomes(loaded)
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from error

    def _outcome_from_row(self, row: object, source: Path) -> GateOutcome:
        if not isinstance(row, Mapping):
            raise ValueError(f"{source}: each outcome must be a mapping.")
        entry = self._declared.get(row.get("id"))  # type: ignore[arg-type]
        if entry is None:
            raise ValueError(
                f"{source}: an outcome names {row.get('id')!r}, which the "
                f"{self._part!r} manifest does not declare."
            )
        if any(
            row.get(key) != getattr(entry, key)
            for key in ("gate", "phase", "criticality")
        ):
            raise ValueError(
                f"{source}: the outcome of {entry.id!r} differs from its entry."
            )
        try:
            status = GateStatus(row.get("status"))
            if status is GateStatus.UNREACHED:
                raise ValueError("a stage never saves an unreached outcome")
            result = None
            if status in (GateStatus.PASSED, GateStatus.FAILED):
                failures = row.get("failures")
                details = row.get("details")
                name = row.get("result_name")
                if (
                    not isinstance(name, str)
                    or not isinstance(failures, list)
                    or not all(isinstance(line, str) for line in failures)
                    or not isinstance(details, Mapping)
                ):
                    raise ValueError("its verdict is malformed")
                result = GateResult(
                    name=name,
                    passed=status is GateStatus.PASSED,
                    failures=tuple(failures),
                    details=dict(details),
                )
            outcome = GateOutcome(
                entry=entry,
                status=status,
                result=result,
                reason=row.get("reason"),
                evidence_sha256=row.get("evidence_sha256"),
            )
        except ValueError as error:
            raise ValueError(
                f"{source}: the outcome of {entry.id!r}: {error}"
            ) from error
        if _canonical(_outcome_record(outcome)) != _canonical(dict(row)):
            raise ValueError(
                f"{source}: the outcome of {entry.id!r} does not rebuild exactly."
            )
        return outcome

    def note_missing_outcomes(self, source: str) -> None:
        """Note a process that may have evaluated entries but saved no outcomes.

        Its entries then have no outcome here: a phase holding them is
        recorded with them ``evidence_absent``, naming ``source``, even when
        the build stopped in that phase.
        """

        with self._lock:
            self._missing.append(str(source))


# ---------------------------------------------------------------------------
# The run a tool has armed, for its gate sites to find
# ---------------------------------------------------------------------------

_ACTIVE_LOCK = threading.Lock()
_ACTIVE: list[USGateEnforcement] = []


@contextmanager
def active_gate_enforcement(
    enforcement: USGateEnforcement,
) -> Iterator[USGateEnforcement]:
    """Arm ``enforcement`` for its part's gate sites while the block runs."""

    with _ACTIVE_LOCK:
        _ACTIVE.append(enforcement)
    try:
        yield enforcement
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE.remove(enforcement)


def current_gate_enforcement(part: str) -> USGateEnforcement:
    """The innermost armed run of ``part``.

    Raises:
        RuntimeError: No run of ``part`` is armed. A gate site runs only
            inside its tool's armed run, so the gate cannot be skipped.
    """

    with _ACTIVE_LOCK:
        armed = list(_ACTIVE)
    for enforcement in reversed(armed):
        if enforcement.part == part:
            return enforcement
    raise RuntimeError(
        f"no {part!r} gate battery is armed: its gate sites run only inside "
        "their tool's armed run (active_gate_enforcement)."
    )

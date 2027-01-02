"""In-memory telemetry and synthetic graph requests for build tests.

``FakeTelemetryEmitter`` is Microcosm's real adapter over an in-memory
``EmitterClient`` (:mod:`test_support.microcosm_build.emitter`). Its
``events`` apply the rules the emitter's telemetry service documents for
turning requests into events, so tests can read run outcomes without the
emitter installed:

- a stage transition finishes the current transition stage, if it is a
  different one, and starts the new one;
- the first calibration epoch sent with ``transition`` moves to the
  ``calibrating`` stage;
- ``complete`` and ``block`` finish the current stage, ``fail`` fails it,
  and each then records the run's outcome;
- requests after the outcome make no events.

Events carry no timestamps and are not sanitized; the emitter's own tests
cover both.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from microcosm.build.telemetry_emitter import LocalTelemetryEmitter, TelemetryRun
from test_support.microcosm_build.emitter import FakeEmitterClient

if TYPE_CHECKING:
    from microcosm.build.stage_resource_use import StageResourceRecorder

BUILD_COMPLETED_MESSAGE = "Microcosm build completed."
BUILD_BLOCKED_MESSAGE = "Validation checks refused the candidate at {phase}."
#: How the service reads a transition's status.
_TRANSITION_STATUSES = {
    "failed": "failed",
    "completed": "completed",
    "passed": "completed",
    "progress": "progress",
    "started": "started",
    "running": "started",
}
#: The measured figures the adapter attaches to the end of each step it
#: recorded (``microcosm.build.stage_resource_use.FIGURE_NAMES``, apart from
#: ``linux_threads_left_out``, a statement the recorder's own tests check).
STEP_FIGURE_NAMES = (
    "tree_peak_footprint_bytes",
    "main_process_peak_footprint_bytes",
    "largest_child_peak_footprint_bytes",
    "main_and_largest_child_peak_footprint_bytes",
    "tree_cpu_user_seconds",
    "tree_cpu_system_seconds",
    "footprint_readings",
    "wall_seconds",
)
#: The adapter's own ``LocalTelemetryEmitter.start``, kept before the shared
#: fixture replaces it with one that returns a ``FakeTelemetryEmitter``. The
#: fixture imports this module before it replaces the method. A test of what
#: the adapter does when it starts the installed emitter (its version check,
#: and stopping a build that must send telemetry) puts it back with
#: ``monkeypatch.setattr(LocalTelemetryEmitter, "start", classmethod(ADAPTER_START))``.
ADAPTER_START = LocalTelemetryEmitter.start.__func__


class _Lifecycle:
    """The emitter service's request-to-event rules, without its storage."""

    def __init__(self) -> None:
        self.transition_stage: str | None = None
        self.last_stage = "created"
        self.finished = False
        self.events: list[dict[str, Any]] = []

    def apply(self, request: Mapping[str, Any]) -> None:
        if self.finished:
            return
        command = request["command"]
        if command == "emit":
            self._add(
                request["event_type"],
                request["status"],
                request.get("stage_id"),
                request.get("message"),
                request.get("details") or {},
            )
        elif command == "stage":
            self._add(
                "stage",
                request.get("status", "started"),
                request["stage_id"],
                request.get("message"),
                request.get("details") or {},
            )
        elif command == "transition_stage":
            self._transition(request)
        elif command == "progress":
            self._add(
                "progress",
                "progress",
                request["stage_id"],
                details={
                    "done": request["done"],
                    "total": request["total"],
                    "unit": request.get("unit"),
                    **(request.get("details") or {}),
                },
            )
        elif command in {"calibration_progress", "transition_calibration_progress"}:
            event = request["event"]
            if event.get("kind") == "calibration_epoch":
                if (
                    command == "transition_calibration_progress"
                    and self.transition_stage != "calibrating"
                ):
                    self._transition({"stage_id": "calibrating"})
                self._add("calibration", "progress", "calibrating", details=event)
        elif command == "fail":
            details = {
                "error_type": request.get("error_type"),
                "failure_class": request.get("failure_class", "build_failure"),
                "failed_during": request.get("failed_during")
                or self.transition_stage
                or self.last_stage,
            }
            if request.get("error_code") is not None:
                details["error_code"] = request["error_code"]
            message = request.get("message")
            self._close_stage("failed", message, details)
            self._add("run", "failed", "failed", message, details)
        elif command == "block":
            check_ids = list(request["blocking_gate_ids"])
            count = request.get("blocking_failure_count")
            details: dict[str, Any] = {
                "phase": request["phase"],
                "blocking_gate_ids": check_ids,
                "blocking_failure_count": len(check_ids) if count is None else count,
            }
            if request.get("gate_statuses") is not None:
                details["gate_statuses"] = dict(request["gate_statuses"])
            self._close_stage()
            self._add(
                "run",
                "blocked",
                "blocked",
                BUILD_BLOCKED_MESSAGE.format(phase=details["phase"]),
                details,
            )
        elif command == "complete":
            self._close_stage()
            self._add("run", "completed", "complete", BUILD_COMPLETED_MESSAGE)
        else:
            raise ValueError(f"unsupported telemetry command {command!r}")

    def _add(
        self,
        event_type: str,
        status: str,
        stage_id: str | None = None,
        message: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.events.append(
            {
                "event_type": event_type,
                "stage_id": stage_id,
                "status": status,
                "message": message or None,
                "details": dict(details or {}),
            }
        )
        if event_type == "run" and status in {"completed", "failed", "blocked"}:
            self.finished = True
            self.transition_stage = None
        elif stage_id is not None:
            self.last_stage = stage_id

    def _transition(self, request: Mapping[str, Any]) -> None:
        stage = request["stage_id"]
        status = _TRANSITION_STATUSES.get(request.get("status", "running"), "progress")
        if status == "started":
            if self.transition_stage == stage:
                status = "progress"
            else:
                self._close_stage()
                self.transition_stage = stage
        elif self.transition_stage == stage:
            if status in {"completed", "failed"}:
                self.transition_stage = None
        else:
            self._close_stage()
        self._add(
            "stage",
            status,
            stage,
            request.get("message"),
            request.get("details") or {},
        )

    def _close_stage(
        self,
        status: str = "completed",
        message: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        if self.transition_stage is not None:
            stage, self.transition_stage = self.transition_stage, None
            self._add("stage", status, stage, message, details)


def telemetry_events(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The events the emitter's telemetry service would make of ``messages``."""
    lifecycle = _Lifecycle()
    for message in messages:
        lifecycle.apply(message)
    return lifecycle.events


def started_step_ends(
    events: Sequence[Mapping[str, Any]],
) -> list[tuple[str, dict[str, Any] | None]]:
    """Each started step and the details of the stage event that ended it.

    A step starts at a ``started`` stage event and ends at the next
    ``completed`` or ``failed`` stage event with its ID. The steps are listed
    in the order they ended, then each step that never ended, with ``None``.
    """
    open_steps: list[str] = []
    ends: list[tuple[str, dict[str, Any] | None]] = []
    for event in events:
        if event["event_type"] != "stage":
            continue
        stage_id, event_status = event["stage_id"], event["status"]
        if event_status == "started" and stage_id not in open_steps:
            open_steps.append(stage_id)
        elif event_status in {"completed", "failed"} and stage_id in open_steps:
            open_steps.remove(stage_id)
            ends.append((stage_id, dict(event["details"])))
    ends.extend((stage_id, None) for stage_id in open_steps)
    return ends


def steps_without_figures(events: Sequence[Mapping[str, Any]]) -> list[str]:
    """The started steps whose end carries no figures, or that never ended."""
    return [
        stage_id
        for stage_id, details in started_step_ends(events)
        if details is None or not set(STEP_FIGURE_NAMES) <= set(details)
    ]


#: Makes the in-memory client of each ``FakeTelemetryEmitter`` built without
#: one; :func:`configure_fake_emitter` and :func:`share_fake_hub` replace it
#: for one test.
client_factory: Callable[[], FakeEmitterClient] = FakeEmitterClient


def configure_fake_emitter(monkeypatch, **options: Any) -> None:
    """Build each ``FakeTelemetryEmitter``'s client with ``options`` in one test."""

    monkeypatch.setattr(
        sys.modules[__name__],
        "client_factory",
        lambda: FakeEmitterClient(**options),
    )


def share_fake_hub(monkeypatch, hub: Any, **options: Any) -> None:
    """Have every fake emitter commit what it is handed to ``hub``.

    ``hub`` is an ``HfApi``-like fake Hub keyed by ``(repository, path)``: run
    files land in ``hub.files``, and staged dataset bundles are committed
    with ``hub.create_commit``, so a test sees both in one place. ``options``
    go to each ``FakeEmitterClient``.
    """

    configure_fake_emitter(monkeypatch, hub_files=hub.files, hub_api=hub, **options)


class FakeTelemetryEmitter(LocalTelemetryEmitter):
    """Microcosm's adapter over an in-memory emitter client."""

    def __init__(
        self,
        run: TelemetryRun,
        *,
        close_service_on_finish: bool = True,
        client: FakeEmitterClient | None = None,
        stage_resources: StageResourceRecorder | None = None,
    ) -> None:
        super().__init__(
            run=run,
            client=client if client is not None else client_factory(),
            close_service_on_finish=close_service_on_finish,
        )
        self.stage_resources = stage_resources

    @property
    def events(self) -> list[dict[str, Any]]:
        return telemetry_events(self.client.telemetry_messages)

    @property
    def messages(self) -> list[Mapping[str, Any]]:
        """The events as event messages, then the graph hand-overs."""
        return [
            *({"action": "event", "event": event} for event in self.events),
            *self.client.orrery_requests,
        ]

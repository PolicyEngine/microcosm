"""The runtime identity a build's first telemetry event carries."""

from __future__ import annotations

import json

import pytest

from microcosm.build import host_resources, telemetry_identity

REQUEST = {"class": "heavy", "cpu": 4.0, "cpu_limit": None, "memory_mib": 131072}


def test_a_modal_stage_reports_its_container_s_resource_request(monkeypatch) -> None:
    monkeypatch.setenv("MICROCOSM_MODAL_RESOURCES", json.dumps(REQUEST))
    identity = telemetry_identity.runtime_identity()
    assert identity.get("modal_resources") == REQUEST


def test_a_build_outside_modal_reports_no_resource_request(monkeypatch) -> None:
    monkeypatch.delenv("MICROCOSM_MODAL_RESOURCES", raising=False)
    identity = telemetry_identity.runtime_identity()
    assert "modal_resources" in identity
    assert identity["modal_resources"] is None


@pytest.mark.parametrize(
    "value",
    [
        "not JSON",
        "[]",
        json.dumps({**REQUEST, "extra": 1}),
        json.dumps({**REQUEST, "cpu": "four"}),
        json.dumps({key: value for key, value in REQUEST.items() if key != "class"}),
    ],
    ids=["not JSON", "a list", "another key", "a text CPU", "no class"],
)
def test_an_unusable_resource_request_is_left_out(monkeypatch, value: str) -> None:
    monkeypatch.setenv("MICROCOSM_MODAL_RESOURCES", value)
    identity = telemetry_identity.runtime_identity()
    assert "modal_resources" in identity
    assert identity["modal_resources"] is None


def test_the_hosts_cpus_and_memory_are_read_through_host_resources(
    monkeypatch,
) -> None:
    """One way of reading the machine (tracker task 1.8 · 1): the same
    figures as before, ``os.cpu_count()`` and the physical memory."""
    monkeypatch.setattr(host_resources, "machine_cpu_count", lambda: 7)
    monkeypatch.setattr(host_resources, "machine_memory_bytes", lambda: 123 * 2**30)
    host = telemetry_identity.runtime_identity()["host"]
    assert (host["cpu_count"], host["memory_bytes"]) == (7, 123 * 2**30)
    monkeypatch.setattr(host_resources, "machine_memory_bytes", lambda: None)
    assert telemetry_identity.runtime_identity()["host"]["memory_bytes"] is None


def test_the_modal_request_is_read_through_host_resources(monkeypatch) -> None:
    monkeypatch.setattr(host_resources, "modal_resources", lambda: REQUEST)
    monkeypatch.delenv("MICROCOSM_MODAL_RESOURCES", raising=False)
    assert telemetry_identity.runtime_identity()["modal_resources"] == REQUEST


PLAN = {"schema_version": 1, "cores": 6, "memory_budget": {"setting": "0.75"}}


def test_the_identity_carries_the_run_s_resource_plan() -> None:
    """Tracker task 1.8 · 4: a run's first event says what it was allowed to
    use; a run without a plan sends the identity it always has."""
    identity = telemetry_identity.runtime_identity(resource_plan=PLAN)
    assert identity.get("resource_plan") == PLAN
    assert "resource_plan" not in telemetry_identity.runtime_identity()


def test_the_adapter_sends_the_resource_plan_in_the_first_event(
    monkeypatch,
) -> None:
    from microcosm.build import telemetry_emitter
    from test_support.microcosm_build.telemetry import ADAPTER_START

    sent: list[dict] = []

    def start_emitter(*, required, telemetry, **options):
        sent.append(dict(telemetry.identity))
        return None

    monkeypatch.setattr(
        telemetry_emitter.LocalTelemetryEmitter, "start", classmethod(ADAPTER_START)
    )
    monkeypatch.setattr(telemetry_emitter, "_start_emitter", start_emitter)
    telemetry_emitter.LocalTelemetryEmitter.start(
        run_id="plan-run", country_code="US", pipeline="us_test", resource_plan=PLAN
    )
    telemetry_emitter.LocalTelemetryEmitter.start(
        run_id="no-plan-run", country_code="US", pipeline="us_test"
    )
    assert [identity.get("resource_plan") for identity in sent] == [PLAN, None]

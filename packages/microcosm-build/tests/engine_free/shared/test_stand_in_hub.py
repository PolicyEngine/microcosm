"""The stand-in Hub's report of requests it could not answer as a Hub would.

The installed-emitter tests fail when ``StandInHub.stray_requests`` names
anything; these requests come from ``http.client`` in the test process, with
no emitter.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Iterator

import pytest

from test_support.microcosm_build.stand_in_hub import StandInHub

REPOSITORY = "microcosm-tests/staged-bundles"
TOKEN = "stand-in-token-not-a-credential"


@pytest.fixture
def stand_in_hub() -> Iterator[StandInHub]:
    hub = StandInHub(token=TOKEN)
    hub.create_repository(REPOSITORY)
    try:
        yield hub
    finally:
        hub.close()


def _send(
    hub: StandInHub, method: str, target: str, body: bytes = b""
) -> tuple[int, bytes]:
    host, port = hub.url.removeprefix("http://").split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=10)
    try:
        connection.request(
            method, target, body=body, headers={"Authorization": f"Bearer {TOKEN}"}
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def test_a_handler_failure_is_answered_with_500_and_reported(
    stand_in_hub: StandInHub,
) -> None:
    status, _ = _send(
        stand_in_hub,
        "POST",
        f"/api/datasets/{REPOSITORY}/preupload/main",
        b"not json",
    )

    assert status == 500
    assert stand_in_hub.statuses("preupload") == [500]
    assert len(stand_in_hub.handler_failures) == 1
    failure = stand_in_hub.handler_failures[0]
    assert failure.startswith(f"POST /api/datasets/{REPOSITORY}/preupload/main: ")
    assert "JSONDecodeError: Expecting value" in failure
    assert stand_in_hub.stray_requests() == [f"handler failure: {failure}"]


def test_unanswered_and_proxy_requests_are_reported(stand_in_hub: StandInHub) -> None:
    unanswered, _ = _send(stand_in_hub, "GET", "/api/not-a-route")
    proxied, _ = _send(stand_in_hub, "GET", "http://127.0.0.1:9/elsewhere")

    assert (unanswered, proxied) == (404, 403)
    assert stand_in_hub.stray_requests() == [
        "unanswered: GET /api/not-a-route",
        "proxy request for http://127.0.0.1:9/elsewhere",
    ]


def test_answered_requests_are_not_reported(stand_in_hub: StandInHub) -> None:
    status, _ = _send(stand_in_hub, "GET", "/api/whoami-v2")

    assert status == 200
    assert stand_in_hub.stray_requests() == []


def test_an_organisation_role_set_for_one_owner_is_reported_for_it_alone(
    stand_in_hub: StandInHub,
) -> None:
    """``whoami`` names the account's role in each organisation that owns a
    repository, ``write`` unless ``set_organisation_role`` set another, as the
    emitter's write-access check reads it (from microcosm-emitter 0.25.0)."""
    stand_in_hub.create_repository("other-owner/staged-bundles")
    stand_in_hub.set_organisation_role("microcosm-tests", "read")

    status, body = _send(stand_in_hub, "GET", "/api/whoami-v2")

    assert status == 200
    answer = json.loads(body)
    assert sorted(answer["orgs"], key=lambda org: org["name"]) == [
        {"type": "org", "name": "microcosm-tests", "roleInOrg": "read"},
        {"type": "org", "name": "other-owner", "roleInOrg": "write"},
    ]
    # The token's own role is unchanged: it is a write token.
    assert answer["auth"]["accessToken"]["role"] == "write"


def test_whoami_lists_each_repositorys_owner_with_the_write_role(
    stand_in_hub: StandInHub,
) -> None:
    """The emitter's write-access check (from microcosm-emitter 0.25.0) reads
    the account's role in the organisation that owns the repository, as the
    Hub reports it for an organisation member with the write role. A
    read-only token is refused by its own role, so the organisations' roles
    stay ``write`` after ``refuse_writes``."""
    stand_in_hub.create_repository("other-owner/staged-bundles")

    answers = []
    for _ in range(2):
        status, body = _send(stand_in_hub, "GET", "/api/whoami-v2")
        assert status == 200
        answers.append(json.loads(body))
        stand_in_hub.refuse_writes()

    for answer in answers:
        assert sorted(answer["orgs"], key=lambda org: org["name"]) == [
            {"type": "org", "name": "microcosm-tests", "roleInOrg": "write"},
            {"type": "org", "name": "other-owner", "roleInOrg": "write"},
        ]
    assert [answer["auth"]["accessToken"]["role"] for answer in answers] == [
        "write",
        "read",
    ]

"""Shared fixtures: a small person+household frame, an ODS writer, and the
autouse guard that keeps every test in this shard away from a live Logbook."""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import EntitySchema, Frame, WeightKind, Weights


@pytest.fixture
def small_frame() -> Frame:
    """Four persons in two households, with an income column."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(4, dtype="int64"),
            "person_household_id": np.asarray([1, 1, 2, 2], dtype="int64"),
            "income": np.asarray([100.0, 0.0, 250.0, 50.0]),
        }
    )
    household = pd.DataFrame({"household_id": np.asarray([1, 2], dtype="int64")})
    return Frame(
        {"person": person, "household": household},
        EntitySchema(group_entities=("household",)),
        {
            "household": Weights(
                values=np.asarray([1000.0, 2000.0]), kind=WeightKind.DESIGN
            )
        },
    )


# --- ODS fixtures -------------------------------------------------------

_ODS_CONTENT_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
  <office:body><office:spreadsheet>{tables}</office:spreadsheet></office:body>
</office:document-content>
"""


def _cell(value: object, *, repeat: int = 1) -> str:
    span = f' table:number-columns-repeated="{repeat}"' if repeat > 1 else ""
    if value is None:
        return f"<table:table-cell{span}/>"
    if isinstance(value, (int, float)):
        return (
            f'<table:table-cell office:value-type="float" '
            f'office:value="{value}"{span}><text:p>{value}</text:p>'
            "</table:table-cell>"
        )
    return (
        f'<table:table-cell office:value-type="string"{span}>'
        f"<text:p>{value}</text:p></table:table-cell>"
    )


def _sheet(name: str, rows: list[list[object]], *, row_repeat: int = 1) -> str:
    span = f' table:number-rows-repeated="{row_repeat}"' if row_repeat > 1 else ""
    body = "".join(
        f"<table:table-row{span}>{''.join(_cell(value) for value in row)}"
        "</table:table-row>"
        for row in rows
    )
    return f'<table:table table:name="{name}">{body}</table:table>'


def _write_ods(
    path: Path,
    tables_xml: str,
    *,
    mimetype: str | None = None,
    store_mimetype: bool = True,
    include_content: bool = True,
) -> Path:
    if mimetype is None:
        from microcosm.build.uk_runtime.ods_tables import ODS_MIME_TYPE

        mimetype = ODS_MIME_TYPE
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "mimetype",
            mimetype,
            compress_type=ZIP_STORED if store_mimetype else ZIP_DEFLATED,
        )
        if include_content:
            archive.writestr(
                "content.xml", _ODS_CONTENT_TEMPLATE.format(tables=tables_xml)
            )
    return path


class ODSBuilder:
    """Build small OpenDocument spreadsheets for tests."""

    cell = staticmethod(_cell)
    sheet = staticmethod(_sheet)
    write = staticmethod(_write_ods)


@pytest.fixture
def ods() -> ODSBuilder:
    """Helpers for writing a small ODS file to a temporary path."""
    return ODSBuilder()


# --- Logbook isolation --------------------------------------------------
#
# The Logbook live store is append-only: a row that reaches it cannot be
# taken back. These tests must never be able to reach it, and "must never"
# has to hold in a shell that already has an operator's credentials
# exported — a developer who has just run an export, or a runner where the
# variables are set for a later job. Per-module ``delenv`` lists did not
# hold: they were written before the ``LOGBOOK_*`` spelling existed, so a
# shell carrying the new names walked straight past them into
# ``_remote_config()`` and out to Supabase.
#
# Two independent guards, because either one alone is a single point of
# failure: the environment is cleared for every test, and the Logbook
# network call is replaced with one that raises. A test that means to
# exercise the remote path stubs ``urlopen`` itself, as several already do;
# a test that means to reach the real network asks for
# ``allow_logbook_network`` and says so in its own body.


def _logbook_environment_names() -> tuple[str, ...]:
    """Every environment variable that can point tests at a live Logbook.

    Both generations of the dual-read window, taken from the window itself
    rather than restated, so adding a variable there cannot leave a hole
    here. ``POPULACE_LOGBOOK_PREV_ROW_DIGEST`` is not in the window (it has
    only ever had one spelling) but it is read from the environment and it
    changes which chain a row claims to extend, so it is cleared too.
    """
    from microcosm.build.logbook_env import LOGBOOK_ENV_LEGACY_NAMES

    names = {"POPULACE_LOGBOOK_PREV_ROW_DIGEST"}
    for preferred, legacy_names in LOGBOOK_ENV_LEGACY_NAMES.items():
        names.add(preferred)
        names.update(legacy_names)
    return tuple(sorted(names))


class UnstubbedLogbookNetworkError(AssertionError):
    """Raised when a test reaches the Logbook live store for real."""


def _refuse_logbook_network(*_args: object, **_kwargs: object) -> None:
    raise UnstubbedLogbookNetworkError(
        "A test tried to open a real Logbook HTTP request. The live store is "
        "append-only, so this is never a harmless mistake. Stub the module's "
        "'urlopen' (see test_logbook.py) to exercise the remote path, or "
        "request the 'allow_logbook_network' fixture if the network is "
        "genuinely the thing under test."
    )


def _logbook_urlopen_holders(real_urlopen: object) -> list[object]:
    """Every imported module whose ``urlopen`` is the Logbook one.

    ``tools/logbook.py`` binds the function at import
    (``from microcosm.build.logbook import urlopen``), so patching the
    defining module alone leaves the CLI's copy live. Rather than name the
    importers — the next one would be missed — this finds every module
    currently holding the same object.
    """
    return [
        module
        for module in list(sys.modules.values())
        if getattr(module, "urlopen", None) is real_urlopen
    ]


@pytest.fixture(autouse=True)
def _isolate_logbook(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Detach every test from any live Logbook the shell may point at.

    Returns the callables it displaced, so the opt-in fixture below can put
    the real ones back without having to guess what they were.
    """
    from microcosm.build import logbook

    for name in _logbook_environment_names():
        monkeypatch.delenv(name, raising=False)

    displaced = {
        "urlopen": logbook.urlopen,
        "open": logbook._NO_REDIRECT_OPENER.open,
    }
    for module in _logbook_urlopen_holders(displaced["urlopen"]):
        monkeypatch.setattr(module, "urlopen", _refuse_logbook_network)
    # The opener is what a surviving reference to the real ``urlopen`` would
    # ultimately call, so guarding it closes the path even for a caller this
    # fixture did not find.
    monkeypatch.setattr(logbook._NO_REDIRECT_OPENER, "open", _refuse_logbook_network)
    return displaced


@pytest.fixture
def allow_logbook_network(
    monkeypatch: pytest.MonkeyPatch, _isolate_logbook: dict[str, object]
) -> None:
    """Opt back in to real Logbook HTTP. Nothing in this suite should need it.

    It exists so the guard above is a policy with a documented exception
    rather than a wall, and so the guard itself can be tested.
    """
    from microcosm.build import logbook

    for module in _logbook_urlopen_holders(_refuse_logbook_network):
        monkeypatch.setattr(module, "urlopen", _isolate_logbook["urlopen"])
    monkeypatch.setattr(logbook._NO_REDIRECT_OPENER, "open", _isolate_logbook["open"])


# The US build tools evaluate their gates through the shared gate battery in
# shadow (microcosm#1585 item 11), except the base builder, the national
# release and the ACS local release tool, whose gates the battery decides and
# which read no switch. A finished shadow flags and warns about any entry it
# did not observe, and the tests here stand stubs in for whole stages, whose
# gate sites a stub skips; so every test runs the tools with their shadows
# off. The shadow's own tests turn them back on with
# ``arm_us_tool_gate_shadows`` (test_support.microcosm_build.us_gate_shadow).
# The name is ``microcosm.build.us_runtime.gate_shadow.US_GATE_SHADOW_SWITCH``,
# spelled out so that this file imports nothing from the US runtime.
_US_GATE_SHADOW_SWITCH = "MICROCOSM_US_GATE_SHADOW"


@pytest.fixture(autouse=True)
def _us_tool_gate_shadows_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_US_GATE_SHADOW_SWITCH, "off")


@pytest.fixture(autouse=True)
def _publication_checks_pass(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Let the publication command's tests run without ``uv`` or the Hub.

    Before an upload or a promotion is handed over, the command runs a
    baseline in a throwaway ``uv`` environment, and a promotion downloads the
    build from the Hub; after it lands, the command reads the Hub again. A
    test that is not about those steps sees them pass here: the simulation
    passes, a promotion reads its build from a folder holding nothing, the Hub
    lists no ``releases.json``, and every check after the hand-over passes.
    Tests marked ``publication_checks`` run the real steps with their own
    fakes.
    """
    if request.node.get_closest_marker("publication_checks"):
        return
    from microcosm.build import release_publication, release_simulation

    passed = release_simulation.SimulationReport(
        status="passed", reason="not run in this test"
    )

    def unread_build(repository, release, build):
        return release_publication.PublishedBuild(
            repository=repository,
            release=release,
            build=build,
            folder=Path("/nonexistent/releases") / release / build,
            release_manifest={},
            build_manifest={},
        )

    def simulate(_build):
        return passed

    # No test depends on uv being installed.
    monkeypatch.setattr(release_simulation, "find_uv", lambda: "uv")
    monkeypatch.setattr(release_publication, "_simulate_upload", simulate)
    monkeypatch.setattr(release_publication, "_published_build", unread_build)
    monkeypatch.setattr(release_publication, "_simulate_published", simulate)
    monkeypatch.setattr(release_publication, "_releases_record", lambda _repo: None)
    monkeypatch.setattr(
        release_publication,
        "_check_hub_copies",
        lambda _prepared, _receipt: release_publication.CheckAfterHandOver(
            "hub_sha256", True, "not run in this test"
        ),
    )
    monkeypatch.setattr(
        release_publication,
        "_check_promotion",
        lambda *_args, **_kwargs: release_publication.CheckAfterHandOver(
            "releases_json", True, "not run in this test"
        ),
    )


@pytest.fixture(autouse=True)
def _report_rules_off(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Treat every release as one whose builds are not verified.

    Upload and promotion apply a build's verification report only to a
    release ``release_is_verified`` names. The publication command's other
    tests are about its contract, simulation, hand-over and collector steps,
    and their folders hold no report, so they see every release as one
    without verification. Tests marked ``report_rules`` see the real
    function.
    """
    if request.node.get_closest_marker("report_rules"):
        return
    from microcosm.build import release_publication

    monkeypatch.setattr(
        release_publication, "release_is_verified", lambda _release_dir: False
    )


@pytest.fixture(scope="session")
def _session_primary_qrf_worker_identities():
    """Attest the real installed worker once; retain pristine identities by key.

    Additional lock keys (such as the sealed legacy lock) are populated
    by the real code on first use in ordinary tests, never by a fabricated identity.
    Import lazily so unrelated build tests need neither US extras nor a probe.
    """
    from copy import deepcopy

    from microcosm.build.us_runtime import worker_identity

    worker_identity.clear_primary_qrf_worker_identity_cache()
    worker_identity.primary_qrf_worker_semantic_identity()
    return deepcopy(worker_identity._PRIMARY_QRF_WORKER_IDENTITY_CACHE)


@pytest.fixture
def prime_primary_qrf_worker_identity(request: pytest.FixtureRequest):
    """Restore the session attestation for pipeline/receipt tests.

    Modules opt in with an autouse fixture. Tests changing identity inputs must
    request ``live_worker_identity`` instead; their mutations never enter the
    session snapshot. Neither public identity factory is replaced.
    """
    if "live_worker_identity" in request.fixturenames:
        yield
        return

    from copy import deepcopy

    from microcosm.build.us_runtime import worker_identity

    identities = request.getfixturevalue("_session_primary_qrf_worker_identities")
    memo = worker_identity._PRIMARY_QRF_WORKER_IDENTITY_CACHE
    worker_identity.clear_primary_qrf_worker_identity_cache()
    memo.update(deepcopy(identities))
    try:
        yield
    finally:
        for key, identity in memo.items():
            # Preserve the original graph even when an artifact test tampers
            # with a working copy; remember newly computed legitimate keys.
            if key not in identities:
                identities[key] = deepcopy(identity)
        worker_identity.clear_primary_qrf_worker_identity_cache()


@pytest.fixture
def live_worker_identity():
    """Opt out of session priming and expose reset for within-test byte edits."""
    from microcosm.build.us_runtime import worker_identity

    clear = worker_identity.clear_primary_qrf_worker_identity_cache
    clear()
    try:
        yield clear
    finally:
        clear()

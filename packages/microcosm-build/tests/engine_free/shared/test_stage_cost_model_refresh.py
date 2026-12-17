"""The tool that refreshes the per-stage cost model from builds' telemetry
(tracker tasks 2.6 · 1 and 3.2 · 1).

``tools/refresh_stage_cost_model.py`` reads US and UK runs from the
collector's read API, or from saved run documents, and rewrites the model file
for a person to commit. The collector here is a loopback stand-in; no test
reaches a real collector.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from microcosm.build.stage_cost_model import (
    RUNS_KEPT,
    SCHEMA_VERSION,
    load_stage_cost_model,
)
from test_support.paths import paths_for

GIB = 2**30
TOKEN = "read-token-for-the-stand-in"
TOKEN_VARIABLE = "MICROCOSM_TELEMETRY_READ_TOKEN"
URL_VARIABLE = "MICROCOSM_TELEMETRY_URL"
TOOL = paths_for("microcosm-build").repository / "tools" / "refresh_stage_cost_model.py"
#: What a UK build's plan records of the households it built (tracker task
#: 3.2 · 1).
RECIPE = {"survey_years": 3, "household_copies": 5}


def _load_tool():
    specification = importlib.util.spec_from_file_location(
        "refresh_stage_cost_model", TOOL
    )
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    specification.loader.exec_module(module)
    return module


def _entry(
    run_id: str, started_at: str, *, pipeline: str, run_kind: str, recipe=None
) -> dict[str, object]:
    """An entry of the calibration stage measured by one run, a US build's
    when ``recipe`` is ``None`` and otherwise a UK build's of that recipe."""
    recipe = recipe or {"survey_years": None, "household_copies": None}
    return {
        "pipeline": pipeline,
        "run_kind": run_kind,
        "stage": "calibrating",
        "sample_fraction": 1.0,
        **recipe,
        "batch_band": None,
        "pooled": False,
        "unmeasured": None,
        "readings": [
            {
                "run_id": run_id,
                "run_started_at": started_at,
                "stage_ended_at": started_at,
                "commit": None,
                "machine": {
                    "kind": "local",
                    "os": "Darwin",
                    "architecture": "arm64",
                    "cpu_model": None,
                    "logical_cpus": 18,
                    "memory_total_bytes": 128 * GIB,
                },
                "threads": None,
                "batch_size": None,
                "tree_peak": {
                    "bytes": 30 * GIB,
                    "measure": "footprint",
                    "source": "heartbeat_readings",
                },
                "main_process_peak": None,
                "worker_peak": None,
                "one_worker_peak": None,
                "cpu_seconds": None,
                "wall_seconds": 1_000.0,
            }
        ],
    }


def _model_file(
    tmp_path: Path,
    *,
    newest_run_started_at: str,
    newest_uk_run_started_at: str | None = None,
) -> Path:
    """A model with one measured stage of a US build, read by a run started
    at ``newest_run_started_at``, and, given ``newest_uk_run_started_at``,
    one of a UK build, read by a run started then."""
    entries = [
        _entry(
            "older-run",
            newest_run_started_at,
            pipeline="us_fiscal_refresh",
            run_kind="release",
        )
    ]
    if newest_uk_run_started_at is not None:
        entries.append(
            _entry(
                "older-uk-run",
                newest_uk_run_started_at,
                pipeline="uk-frs-calibration",
                run_kind="calibration",
                recipe=RECIPE,
            )
        )
    document = {
        "kind": "microcosm_stage_cost_model",
        "schema_version": SCHEMA_VERSION,
        "runs_kept": RUNS_KEPT,
        "entries": entries,
    }
    path = tmp_path / "stage_cost_model.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def _calibrating(model_path: Path):
    """The calibration stage's entry and its tree peak, which must be there."""
    entry = load_stage_cost_model(model_path).find(
        "us_fiscal_refresh", "calibrating", run_kind="release"
    )
    assert entry is not None, "the model has no calibration entry"
    tree_peak = entry.figure("tree_peak")
    assert tree_peak is not None, "the calibration entry has no tree peak"
    return entry, tree_peak.value


def _run_document(
    run_id: str, started_at: str, *, peak: int, country_code: str = "US"
) -> dict[str, object]:
    """A run whose calibration stage peaked at ``peak``: a US release build,
    or, for ``GB``, a UK calibration that records its recipe and reports that
    it computed every step of its graph."""
    uk = country_code == "GB"
    environment = {
        "kind": "local",
        "os": "Darwin",
        "architecture": "arm64",
        "cpu_model": "Apple M5 Max",
        "logical_cpus": 18,
        "memory_total_bytes": 128 * GIB,
    }

    def event(sequence, event_type, status, timestamp, **details):
        return {
            "schema_version": 1,
            "event_id": f"{run_id}-{sequence}",
            "run_id": run_id,
            "producer_id": "producer",
            "sequence": sequence,
            "timestamp": timestamp,
            "event_type": event_type,
            "stage_id": "calibrating",
            "status": status,
            "message": None,
            "details": details,
            "resources": {
                "cpu_user_seconds": float(sequence),
                "cpu_system_seconds": 0.0,
                "rss_bytes": GIB,
                "peak_rss_bytes": GIB,
            },
        }

    day = started_at[:10]
    reading = {
        "stages": ["calibrating"],
        "process_tree": {"interval_memory_peak_bytes": peak, "memory_bytes": peak},
    }
    identity: dict[str, object] = {"git_commit": "d" * 40}
    if uk:
        identity["resource_plan"] = {"household_recipe": dict(RECIPE)}
    events = [
        {
            **event(0, "run", "started", started_at),
            "stage_id": "created",
            "details": {"identity": identity},
        },
        event(1, "stage", "started", f"{day}T10:00:00Z"),
        event(2, "heartbeat", "progress", f"{day}T10:00:30Z", reading=reading),
        event(3, "stage", "completed", f"{day}T10:01:00Z"),
    ]
    if uk:
        events.append(
            {
                **event(
                    4,
                    "stage",
                    "completed",
                    f"{day}T10:01:01Z",
                    nodes_total=2,
                    nodes_reused=0,
                    nodes_computed=2,
                ),
                "stage_id": "graph_steps",
            }
        )
    return {
        "run": {
            "run_id": run_id,
            "country_code": country_code,
            "pipeline": "uk-frs-calibration" if uk else "us_fiscal_refresh",
            "run_kind": "calibration" if uk else "release",
            "status": "completed",
            "started_at": started_at,
            "environment": environment,
        },
        "events": events,
    }


class _Collector:
    """The collector's read API on a loopback port: one country's runs a page
    at a time, newest first, and each run's document; every request needs
    the token."""

    def __init__(self, documents: list[dict[str, object]]) -> None:
        self.documents = {doc["run"]["run_id"]: doc for doc in documents}
        self.summaries = sorted(
            (
                {
                    "run_id": doc["run"]["run_id"],
                    "country_code": doc["run"]["country_code"],
                    "started_at": doc["run"]["started_at"],
                    "registered_at": doc["run"]["started_at"],
                    "status": doc["run"]["status"],
                    "pipeline": doc["run"]["pipeline"],
                    "reading": None,
                }
                for doc in documents
            ),
            key=lambda summary: summary["started_at"],
            reverse=True,
        )
        self.requests: list[str] = []
        #: The country each request for a page of runs named.
        self.listed: list[str] = []
        self.tokens: list[str | None] = []
        #: Paths answered with a redirect to ``/elsewhere``, or by closing
        #: the connection with no answer.
        self.redirected: set[str] = set()
        self.dropped: set[str] = set()
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments) -> None:
                return None

            def do_GET(self) -> None:  # noqa: N802 (http.server's naming)
                collector.requests.append(self.path)
                collector.tokens.append(self.headers.get("X-Telemetry-Read-Token"))
                if self.headers.get("X-Telemetry-Read-Token") != TOKEN:
                    self._answer(401, {"detail": "read token required"})
                    return
                parts = urlsplit(self.path)
                if parts.path in collector.redirected:
                    self.send_response(302)
                    self.send_header("Location", f"{collector.url}/elsewhere")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if parts.path in collector.dropped:
                    self.close_connection = True
                    return
                if parts.path == "/v2/runs":
                    query = parse_qs(parts.query)
                    country = query.get("country", [None])
                    if country not in (["US"], ["GB"]):
                        self._answer(400, {"detail": f"country {country!r}"})
                        return
                    collector.listed.append(country[0])
                    self._answer(
                        200,
                        collector.page(country[0], query.get("before", [None])[0]),
                    )
                elif parts.path.startswith("/v2/runs/"):
                    run_id = parts.path.removeprefix("/v2/runs/")
                    if run_id in collector.documents:
                        self._answer(200, collector.documents[run_id])
                    else:
                        self._answer(404, {"detail": "run not found"})
                else:
                    self._answer(404, {"detail": "no route"})

            def _answer(self, code: int, body: object) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def page(self, country: str, before: str | None) -> dict[str, object]:
        """One of ``country``'s runs per page, so the tool must follow
        ``next_before``."""
        summaries = [
            summary for summary in self.summaries if summary["country_code"] == country
        ]
        start = 0 if before is None else int(before)
        runs = summaries[start : start + 1]
        following = start + 1 if start + 1 < len(summaries) else None
        return {
            "runs": runs,
            "next_before": None if following is None else str(following),
        }

    @property
    def url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"


@pytest.fixture
def collector_with(request) -> Iterator:
    started: list[_Collector] = []

    def start(documents: list[dict[str, object]]) -> _Collector:
        collector = _Collector(documents)
        collector.thread.start()
        started.append(collector)
        return collector

    yield start
    for collector in started:
        collector.server.shutdown()
        collector.server.server_close()


def test_run_files_refresh_the_model_and_the_changes_are_printed(
    tmp_path, capsys
) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps(_run_document("newer-run", "2026-12-06T09:00:00Z", peak=36 * GIB))
    )
    assert tool.main(["--model", str(model), "--run-file", str(run_file)]) == 0
    entry, tree_peak = _calibrating(model)
    assert [reading.run_id for reading in entry.readings] == ["newer-run", "older-run"]
    assert tree_peak == 36 * GIB
    output = capsys.readouterr().out
    assert "us_fiscal_refresh release calibrating" in output
    assert "tree_peak" in output and "newer-run" in output


def test_a_dry_run_prints_the_changes_and_writes_nothing(tmp_path, capsys) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps(_run_document("newer-run", "2026-12-06T09:00:00Z", peak=36 * GIB))
    )
    code = tool.main(["--model", str(model), "--run-file", str(run_file), "--dry-run"])
    assert code == 0
    assert model.read_bytes() == before
    assert "tree_peak" in capsys.readouterr().out


def test_the_collector_is_read_for_runs_since_the_models_newest(
    tmp_path, monkeypatch, capsys, collector_with
) -> None:
    """Runs that started before the model's newest reading's run are not read
    again; that run itself is, since its later stages may have ended since."""
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-03T00:00:00Z")
    collector = collector_with(
        [
            _run_document("old-run", "2026-12-01T00:00:00Z", peak=99 * GIB),
            _run_document("older-run", "2026-12-03T00:00:00Z", peak=31 * GIB),
            _run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB),
        ]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    monkeypatch.delenv(URL_VARIABLE, raising=False)
    assert tool.main(["--model", str(model), "--collector-url", collector.url]) == 0
    entry, tree_peak = _calibrating(model)
    assert [reading.run_id for reading in entry.readings] == ["new-run", "older-run"]
    assert tree_peak == 34 * GIB
    read = [path for path in collector.requests if path.startswith("/v2/runs/")]
    assert sorted(read) == ["/v2/runs/new-run", "/v2/runs/older-run"]
    assert set(collector.tokens) == {TOKEN}
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err


def test_each_country_is_read_from_its_newest_run_in_the_model(
    tmp_path, monkeypatch, capsys, collector_with
) -> None:
    """Tracker task 3.2 · 1: the tool lists the collector's US runs and its UK
    (``GB``) runs apart, each from the newest run of that country the model
    has read, an entry with survey years being a UK build's, and reads them
    in order of their start, newest first."""
    tool = _load_tool()
    model = _model_file(
        tmp_path,
        newest_run_started_at="2026-12-03T00:00:00Z",
        newest_uk_run_started_at="2026-12-05T00:00:00Z",
    )
    collector = collector_with(
        [
            _run_document("old-run", "2026-12-01T00:00:00Z", peak=99 * GIB),
            _run_document("older-run", "2026-12-03T00:00:00Z", peak=31 * GIB),
            _run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB),
            _run_document(
                "old-uk-run", "2026-12-04T00:00:00Z", peak=99 * GIB, country_code="GB"
            ),
            _run_document(
                "older-uk-run", "2026-12-05T00:00:00Z", peak=7 * GIB, country_code="GB"
            ),
            _run_document(
                "new-uk-run", "2026-12-07T00:00:00Z", peak=8 * GIB, country_code="GB"
            ),
        ]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    monkeypatch.delenv(URL_VARIABLE, raising=False)
    assert tool.main(["--model", str(model), "--collector-url", collector.url]) == 0
    assert set(collector.listed) == {"US", "GB"}
    read = [path for path in collector.requests if path.startswith("/v2/runs/")]
    assert read == [
        "/v2/runs/new-uk-run",
        "/v2/runs/new-run",
        "/v2/runs/older-uk-run",
        "/v2/runs/older-run",
    ]
    refreshed = load_stage_cost_model(model)
    us_entry, tree_peak = _calibrating(model)
    assert [reading.run_id for reading in us_entry.readings] == ["new-run", "older-run"]
    assert tree_peak == 34 * GIB
    uk_entry = refreshed.find(
        "uk-frs-calibration", "calibrating", run_kind="calibration", **RECIPE
    )
    assert uk_entry is not None
    assert [reading.run_id for reading in uk_entry.readings] == [
        "new-uk-run",
        "older-uk-run",
    ]
    assert uk_entry.figure("tree_peak").value == 8 * GIB
    assert "skipped" not in capsys.readouterr().out


def test_since_names_the_first_start_read_for_both_countries(
    tmp_path, monkeypatch, collector_with
) -> None:
    """Review round 2: ``--since`` replaces each country's newest run in the
    model as the earliest start read."""
    tool = _load_tool()
    model = _model_file(
        tmp_path,
        newest_run_started_at="2026-12-03T00:00:00Z",
        newest_uk_run_started_at="2026-12-05T00:00:00Z",
    )
    collector = collector_with(
        [
            _run_document("older-run", "2026-12-03T00:00:00Z", peak=31 * GIB),
            _run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB),
            _run_document(
                "old-uk-run", "2026-12-04T00:00:00Z", peak=9 * GIB, country_code="GB"
            ),
            _run_document(
                "older-uk-run", "2026-12-05T00:00:00Z", peak=7 * GIB, country_code="GB"
            ),
            _run_document(
                "new-uk-run", "2026-12-07T00:00:00Z", peak=8 * GIB, country_code="GB"
            ),
        ]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    monkeypatch.delenv(URL_VARIABLE, raising=False)
    arguments = ["--model", str(model), "--collector-url", collector.url]
    assert tool.main([*arguments, "--since", "2026-12-04T12:00:00Z", "--dry-run"]) == 0
    read = [path for path in collector.requests if path.startswith("/v2/runs/")]
    assert read == [
        "/v2/runs/new-uk-run",
        "/v2/runs/new-run",
        "/v2/runs/older-uk-run",
    ]


def test_a_country_the_model_has_no_reading_of_is_read_from_its_first_run(
    tmp_path, monkeypatch, collector_with
) -> None:
    """Review round 1: with a model that holds only a UK build's entry, every
    US run is listed, and the UK runs from the model's newest UK run on."""
    tool = _load_tool()
    model = tmp_path / "stage_cost_model.json"
    model.write_text(
        json.dumps(
            {
                "kind": "microcosm_stage_cost_model",
                "schema_version": SCHEMA_VERSION,
                "runs_kept": RUNS_KEPT,
                "entries": [
                    _entry(
                        "older-uk-run",
                        "2026-12-05T00:00:00Z",
                        pipeline="uk-frs-calibration",
                        run_kind="calibration",
                        recipe=RECIPE,
                    )
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    collector = collector_with(
        [
            _run_document("old-run", "2026-12-01T00:00:00Z", peak=30 * GIB),
            _run_document(
                "old-uk-run", "2026-12-04T00:00:00Z", peak=9 * GIB, country_code="GB"
            ),
            _run_document(
                "older-uk-run", "2026-12-05T00:00:00Z", peak=7 * GIB, country_code="GB"
            ),
        ]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    monkeypatch.delenv(URL_VARIABLE, raising=False)
    assert tool.main(["--model", str(model), "--collector-url", collector.url]) == 0
    read = [path for path in collector.requests if path.startswith("/v2/runs/")]
    assert read == ["/v2/runs/older-uk-run", "/v2/runs/old-run"]
    entry, tree_peak = _calibrating(model)
    assert [reading.run_id for reading in entry.readings] == ["old-run"]
    assert tree_peak == 30 * GIB


def test_the_collectors_address_may_come_from_its_variable(
    tmp_path, monkeypatch, collector_with
) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    collector = collector_with(
        [_run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB)]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    monkeypatch.setenv(URL_VARIABLE, collector.url)
    assert tool.main(["--model", str(model), "--run-id", "new-run"]) == 0
    assert collector.requests == ["/v2/runs/new-run"]


def test_reading_the_collector_without_a_token_is_refused_before_any_request(
    tmp_path, monkeypatch, capsys, collector_with
) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    collector = collector_with([])
    monkeypatch.delenv(TOKEN_VARIABLE, raising=False)
    assert tool.main(["--model", str(model), "--collector-url", collector.url]) == 2
    assert collector.requests == []
    assert TOKEN_VARIABLE in capsys.readouterr().err
    assert model.read_bytes() == before


def test_a_collector_that_refuses_the_token_stops_the_refresh(
    tmp_path, monkeypatch, capsys, collector_with
) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    collector = collector_with(
        [_run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB)]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, "a-wrong-token")
    assert tool.main(["--model", str(model), "--collector-url", collector.url]) == 1
    captured = capsys.readouterr()
    assert "401" in captured.err
    assert "a-wrong-token" not in captured.out + captured.err
    assert model.read_bytes() == before


def test_a_redirect_is_not_followed_with_the_token(
    tmp_path, monkeypatch, capsys, collector_with
) -> None:
    """The read token goes to the collector's address alone: a redirect
    stops the refresh, and the address it names gets no request."""
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    collector = collector_with(
        [_run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB)]
    )
    collector.redirected.add("/v2/runs/new-run")
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    code = tool.main(
        ["--model", str(model), "--collector-url", collector.url, "--run-id", "new-run"]
    )
    assert "/elsewhere" not in collector.requests
    assert code == 1
    assert "302" in capsys.readouterr().err
    assert model.read_bytes() == before


def test_a_connection_closed_without_an_answer_stops_the_refresh(
    tmp_path, monkeypatch, capsys, collector_with
) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    collector = collector_with(
        [_run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB)]
    )
    collector.dropped.add("/v2/runs/new-run")
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    try:
        code = tool.main(
            [
                "--model",
                str(model),
                "--collector-url",
                collector.url,
                "--run-id",
                "new-run",
            ]
        )
    except Exception as error:  # the tool's error message, not a traceback
        pytest.fail(f"the refresh ended in {type(error).__name__}: {error}")
    assert code == 1
    assert "/v2/runs/new-run" in capsys.readouterr().err
    assert model.read_bytes() == before


@pytest.mark.parametrize("token", [f"{TOKEN}\r", f"{TOKEN}\n", f" {TOKEN}"])
def test_a_token_with_white_space_is_refused_and_not_printed(
    tmp_path, monkeypatch, capsys, collector_with, token
) -> None:
    """A token copied with a line break would be refused by Python's HTTP
    client in a message that holds it; the tool refuses it first, by name."""
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    collector = collector_with(
        [_run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB)]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, token)
    code = tool.main(
        ["--model", str(model), "--collector-url", collector.url, "--run-id", "new-run"]
    )
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err
    assert code == 2
    assert TOKEN_VARIABLE in captured.err
    assert collector.requests == []
    assert model.read_bytes() == before


@pytest.mark.parametrize("address", ["collector.invalid", "ftp://collector.invalid"])
def test_an_address_that_is_not_http_is_refused(
    tmp_path, monkeypatch, capsys, address
) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    try:
        code = tool.main(
            ["--model", str(model), "--collector-url", address, "--run-id", "a-run"]
        )
    except Exception as error:  # the tool's error message, not a traceback
        pytest.fail(f"the refresh ended in {type(error).__name__}: {error}")
    assert code == 2
    assert "http" in capsys.readouterr().err


@pytest.mark.parametrize(
    "address_template",
    [
        # No host: Python's HTTP client connects to an empty host name, which
        # resolves to this machine, so the token would reach its port.
        "http://:{port}",
        "http://user@:{port}",
        # A port that is not a number, and an unclosed IPv6 bracket.
        "http://127.0.0.1:not-a-port",
        "http://[::1",
    ],
)
def test_an_address_without_a_host_or_with_a_malformed_part_is_refused(
    tmp_path, monkeypatch, capsys, collector_with, address_template
) -> None:
    """Review round 3: the address check sends nothing to an address that
    names no host, and a malformed address is a usage error, not a
    traceback or a connection failure."""
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    collector = collector_with(
        [_run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB)]
    )
    port = collector.server.server_address[1]
    address = address_template.format(port=port)
    monkeypatch.setenv(TOKEN_VARIABLE, TOKEN)
    try:
        code = tool.main(
            ["--model", str(model), "--collector-url", address, "--run-id", "new-run"]
        )
    except Exception as error:  # the tool's error message, not a traceback
        pytest.fail(f"the refresh ended in {type(error).__name__}: {error}")
    captured = capsys.readouterr()
    assert collector.requests == []
    assert code == 2
    assert "host" in captured.err
    assert TOKEN not in captured.out + captured.err
    assert model.read_bytes() == before


def test_a_token_outside_printable_ascii_is_refused_and_not_printed(
    tmp_path, monkeypatch, capsys, collector_with
) -> None:
    """Review round 3: Python's HTTP client cannot send a header holding a
    character outside Latin-1, and HTTP header values are printable ASCII;
    the tool refuses such a token by name before any request."""
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    collector = collector_with(
        [_run_document("new-run", "2026-12-06T09:00:00Z", peak=34 * GIB)]
    )
    monkeypatch.setenv(TOKEN_VARIABLE, f"{TOKEN}\N{EURO SIGN}")
    code = tool.main(
        ["--model", str(model), "--collector-url", collector.url, "--run-id", "new-run"]
    )
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err
    assert code == 2
    assert TOKEN_VARIABLE in captured.err
    assert collector.requests == []
    assert model.read_bytes() == before


def test_a_run_the_collector_lists_as_running_is_named(tmp_path, capsys) -> None:
    """Its stages that end after this refresh are read at a later refresh
    only when it is the newest run or is named, so the tool names it."""
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    document = _run_document("running-run", "2026-12-06T09:00:00Z", peak=36 * GIB)
    document["run"]["status"] = "running"
    run_file = tmp_path / "running.json"
    run_file.write_text(json.dumps(document))
    assert tool.main(["--model", str(model), "--run-file", str(run_file)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(
        line.startswith("running-run:")
        and "running" in line.removeprefix("running-run")
        for line in lines
    ), lines


def test_a_skipped_run_is_named(tmp_path, capsys) -> None:
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    before = model.read_bytes()
    document = _run_document(
        "populace-us-sample-build-20261206T090000Z-0a1b2c3d",
        "2026-12-06T09:00:00Z",
        peak=3 * GIB,
    )
    run_file = tmp_path / "sample.json"
    run_file.write_text(json.dumps(document))
    assert tool.main(["--model", str(model), "--run-file", str(run_file)]) == 0
    output = capsys.readouterr().out
    assert "populace-us-sample-build-20261206T090000Z-0a1b2c3d" in output
    assert "skipped" in output
    assert model.read_bytes() == before


def test_the_tool_refreshes_the_packaged_model_by_default() -> None:
    tool = _load_tool()
    packaged = load_stage_cost_model()
    assert tool.DEFAULT_MODEL.is_file()
    assert (
        tool.DEFAULT_MODEL.resolve()
        == (
            paths_for("microcosm-build").package
            / "src"
            / "microcosm"
            / "build"
            / "stage_cost_model.json"
        ).resolve()
    )
    assert load_stage_cost_model(tool.DEFAULT_MODEL) == packaged


# ---------------------------------------------------------------------------
# Memory with one worker, against 28 GiB (tracker task 3.1 · 2)
# ---------------------------------------------------------------------------

ONE_MOMENT = "the main process and its largest child at one reading"
AT_MOST = "at most the main process's peak plus one worker's peak"
WHOLE_TREE = "the whole process tree"


def _peak(gib: float | None) -> dict[str, object] | None:
    if gib is None:
        return None
    return {
        "bytes": int(gib * GIB),
        "measure": "footprint",
        "source": "stage_end_figures",
    }


def _reading(
    run_id: str,
    started_at: str,
    *,
    tree: float | None = None,
    main: float | None = None,
    worker: float | None = None,
    one_worker: float | None = None,
    commit: str | None = "e" * 40,
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "run_started_at": started_at,
        "stage_ended_at": started_at,
        "commit": commit,
        "machine": {
            "kind": "local",
            "os": "Darwin",
            "architecture": "arm64",
            "cpu_model": None,
            "logical_cpus": 18,
            "memory_total_bytes": 128 * GIB,
        },
        "threads": None,
        "batch_size": None,
        "tree_peak": _peak(tree),
        "main_process_peak": _peak(main),
        "worker_peak": _peak(worker),
        "one_worker_peak": _peak(one_worker),
        "cpu_seconds": None,
        "wall_seconds": None,
    }


def _steps_entry(
    stage: str,
    readings: list[dict[str, object]],
    *,
    pipeline: str = "us_fiscal_refresh",
    run_kind: str = "release",
    sample_fraction: float = 1.0,
    band: str | None = None,
    recipe: dict[str, int] | None = None,
) -> dict[str, object]:
    """An entry of ``stage``, a US build's unless ``recipe`` names a UK
    build's survey years and household copies."""
    return {
        "pipeline": pipeline,
        "run_kind": run_kind,
        "stage": stage,
        "sample_fraction": sample_fraction,
        **(recipe or {"survey_years": None, "household_copies": None}),
        "batch_band": band,
        "pooled": band is not None,
        "unmeasured": None if readings else "No run has measured it.",
        "readings": readings,
    }


def _steps_model(tmp_path: Path) -> Path:
    """A model with steps above, at and below 28 GiB, each counted a
    different way, and entries the comparison leaves out."""
    day = "2026-12-0{}T00:00:00Z".format
    entries = [
        # Measured at one reading: the newest is judged, not the largest
        # of the three kept.
        _steps_entry(
            "materialize",
            [
                _reading("local-new", day(5), tree=60, main=25, one_worker=30),
                _reading("local-old", day(4), tree=70, main=26, one_worker=40),
            ],
            pipeline="us_acs_local_release",
            run_kind="build",
        ),
        # A pooled step without the figure: its two batch bands count as
        # one step, at the larger.
        _steps_entry(
            "december_ssi_amounts",
            [_reading("ssi-small", day(3), tree=50, main=20, worker=9)],
            band="up_to_2000",
        ),
        _steps_entry(
            "december_ssi_amounts",
            [_reading("ssi-large", day(3), tree=50, main=20, worker=12)],
            band="over_2000",
        ),
        # Neither: the whole process tree.
        _steps_entry(
            "calibrating", [_reading("calibration", day(2), tree=36, main=33)]
        ),
        # Exactly 28 GiB is within.
        _steps_entry("qa", [_reading("qa-run", day(2), tree=40, one_worker=28)]),
        # A newest reading within, after an older one above.
        _steps_entry(
            "finalize",
            [
                _reading("finalize-new", day(5), tree=20),
                _reading("finalize-old", day(4), tree=40),
            ],
        ),
        # Unmeasured.
        _steps_entry("package", []),
        # Left out: a dry run repeats a release's steps, and a sample run
        # is not full-size.
        _steps_entry(
            "calibrating", [_reading("dry", day(2), tree=90)], run_kind="dry_run"
        ),
        _steps_entry(
            "calibrating",
            [_reading("sample", day(2), tree=50)],
            sample_fraction=0.05,
        ),
    ]
    document = {
        "kind": "microcosm_stage_cost_model",
        "schema_version": SCHEMA_VERSION,
        "runs_kept": RUNS_KEPT,
        "entries": entries,
    }
    path = tmp_path / "stage_cost_model.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def _skipped_run_file(tmp_path: Path) -> Path:
    """A run the tool skips (it records no machine), so the model is read and
    nothing merged."""
    document = _run_document("no-machine", "2026-12-06T09:00:00Z", peak=GIB)
    document["run"]["environment"] = {}
    path = tmp_path / "skipped.json"
    path.write_text(json.dumps(document))
    return path


def _one_worker_lines(output: str) -> list[str]:
    lines = output.splitlines()
    [start] = [
        index for index, line in enumerate(lines) if line.startswith("Memory with one")
    ]
    [end] = [
        index for index, line in enumerate(lines) if line.startswith("Steps above")
    ]
    return lines[start : end + 1]


def test_the_limit_is_28_gib() -> None:
    assert _load_tool().ONE_WORKER_LIMIT_BYTES == 28 * GIB


def test_a_dry_run_prints_each_step_above_28_gib_largest_first(
    tmp_path, capsys
) -> None:
    tool = _load_tool()
    model = _steps_model(tmp_path)
    before = model.read_bytes()
    code = tool.main(
        [
            "--model",
            str(model),
            "--run-file",
            str(_skipped_run_file(tmp_path)),
            "--dry-run",
        ]
    )
    assert code == 0
    assert model.read_bytes() == before
    lines = _one_worker_lines(capsys.readouterr().out)
    listed = lines[1:-1]
    assert len(listed) == 3, lines
    calibrating, ssi, materialize = listed
    assert "us_fiscal_refresh release calibrating:" in calibrating
    assert "36.00 GiB footprint" in calibrating
    assert WHOLE_TREE in calibrating
    assert "run calibration" in calibrating
    assert "commit eeeeeeeeeeee" in calibrating
    assert "us_fiscal_refresh release december_ssi_amounts batches over_2000:" in ssi
    assert "32.00 GiB footprint" in ssi
    assert AT_MOST in ssi
    assert "run ssi-large" in ssi
    assert "us_acs_local_release build materialize:" in materialize
    assert "30.00 GiB footprint" in materialize
    assert ONE_MOMENT in materialize
    assert "run local-new" in materialize
    for line in listed:
        assert not any(left_out in line for left_out in ("dry", "sample", "qa-run"))
    assert lines[-1] == "Steps above 28 GiB: 3; within: 2; unmeasured: 1."


def test_builds_of_other_survey_years_or_copies_are_steps_of_their_own(
    tmp_path, capsys
) -> None:
    """A UK step's entries of different survey years or household copies are
    different builds (tracker task 3.2 · 1), so each is a step of its own:
    one above 28 GiB and one within, not one step at the larger. Only a
    pooled step's batch bands count as one step."""
    tool = _load_tool()
    day = "2026-12-0{}T00:00:00Z".format
    entries = [
        _steps_entry(
            "calibrating",
            [_reading(run_id, day(5), tree=tree)],
            pipeline="uk-frs-calibration",
            run_kind="calibration",
            recipe=recipe,
        )
        for run_id, tree, recipe in (
            ("one-year", 20, {"survey_years": 1, "household_copies": 1}),
            ("three-years", 30, RECIPE),
        )
    ]
    model = tmp_path / "stage_cost_model.json"
    model.write_text(
        json.dumps(
            {
                "kind": "microcosm_stage_cost_model",
                "schema_version": SCHEMA_VERSION,
                "runs_kept": RUNS_KEPT,
                "entries": entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    code = tool.main(
        [
            "--model",
            str(model),
            "--run-file",
            str(_skipped_run_file(tmp_path)),
            "--dry-run",
        ]
    )
    assert code == 0
    lines = _one_worker_lines(capsys.readouterr().out)
    [listed] = lines[1:-1]
    assert "survey years 3 household copies 5" in listed
    assert "30.00 GiB footprint" in listed
    assert lines[-1] == "Steps above 28 GiB: 1; within: 1; unmeasured: 0."


def test_the_comparison_reads_the_model_after_the_refresh(tmp_path, capsys) -> None:
    """Printed after the figures that moved, for the model as refreshed: a
    newer run's reading is the one judged."""
    tool = _load_tool()
    model = _model_file(tmp_path, newest_run_started_at="2026-12-01T00:00:00Z")
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps(_run_document("newer-run", "2026-12-06T09:00:00Z", peak=36 * GIB))
    )
    assert tool.main(["--model", str(model), "--run-file", str(run_file)]) == 0
    output = capsys.readouterr().out
    assert output.index("figures changed") < output.index("Memory with one")
    lines = _one_worker_lines(output)
    [listed] = lines[1:-1]
    assert "us_fiscal_refresh release calibrating:" in listed
    assert "36.00 GiB footprint" in listed
    assert WHOLE_TREE in listed
    assert "run newer-run" in listed
    assert "commit dddddddddddd" in listed
    assert lines[-1] == "Steps above 28 GiB: 1; within: 0; unmeasured: 0."

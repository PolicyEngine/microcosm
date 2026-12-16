"""Refresh the per-stage cost model from US and UK builds' telemetry
(tracker tasks 2.6 · 1 and 3.2 · 1).

Reads runs from the telemetry collector's read API, or from saved run
documents (what ``GET /v2/runs/{run_id}`` returns), takes each completed
stage's reading (:mod:`microcosm.build.stage_cost_readings`, which also says
which runs are skipped and why), merges them into the model
(:func:`microcosm.build.stage_cost_model.merge_readings`: each entry keeps
its three newest runs), prints every figure that moved, and rewrites the
model file in place for a person to review and commit. The packaged model
(``stage_cost_model.json`` in ``microcosm.build``) is the default.

The collector lists one country's runs at a time, so the tool lists the US
runs (``US``) and the UK runs (``GB``) apart, each from the newest run of
that country the model has read: a reading in an entry with survey years is
a UK build's (the UK records its household recipe; the US records none).
It then reads the runs of both countries in order of their start, newest
first.

Usage::

    # Every US and UK run the collector holds that started at or after the
    # newest run of its country the model has read (that run itself is read
    # again, since its later stages may have ended since):
    MICROCOSM_TELEMETRY_URL=https://<collector host> \\
    MICROCOSM_TELEMETRY_READ_TOKEN=<read token> \\
        uv run python tools/refresh_stage_cost_model.py

    # Named runs, or runs saved from the collector, without writing:
    uv run python tools/refresh_stage_cost_model.py --run-id <run ID> --dry-run
    uv run python tools/refresh_stage_cost_model.py --run-file run.json

The read token comes only from ``MICROCOSM_TELEMETRY_READ_TOKEN`` and is never
printed. It goes only to the collector's address: a redirect is not followed.
The tool only reads the collector; it sends it nothing. A run the collector
lists as running is named, since its stages that end later are read again
only while no run of its country the model holds started after it, or when it
is named with ``--run-id``.

Exit codes: 0 when the model was refreshed (or a dry run printed what would
change); 1 when the collector refused a request, answered with a redirect,
could not be reached or closed the connection, a request could not be sent,
or a run file could not be read; 2 for a usage error, before any request: no
collector address, or one that is not an http:// or https:// address naming
a host; no read token, or one holding a character other than visible ASCII;
or a model file that is not a model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from microcosm.build.stage_cost_model import (
    Figure,
    FigureChange,
    KeyedReading,
    StageCostModel,
    StageCostModelError,
    load_stage_cost_model,
    merge_readings,
    model_text,
    write_stage_cost_model,
)
from microcosm.build.stage_cost_readings import UK_COUNTRY_CODE, readings_from_run

DEFAULT_MODEL = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "stage_cost_model.json"
)
URL_VARIABLE = "MICROCOSM_TELEMETRY_URL"
TOKEN_VARIABLE = "MICROCOSM_TELEMETRY_READ_TOKEN"
TOKEN_HEADER = "X-Telemetry-Read-Token"
US_COUNTRY_CODE = "US"
#: The countries whose runs the collector is listed for, each apart.
COUNTRIES = (US_COUNTRY_CODE, UK_COUNTRY_CODE)
PAGE_SIZE = 50
REQUEST_TIMEOUT_SECONDS = 120.0


class _RefreshError(Exception):
    """A request or file the refresh cannot go on without."""


class _UsageError(Exception):
    """The collector's address or read token is missing or malformed."""


class _NoRedirects(HTTPRedirectHandler):
    """Answers a redirect with its own status instead of following it, so the
    read token goes to the collector's address alone."""

    def redirect_request(self, *arguments: object, **options: object) -> None:
        return None


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh the per-stage cost model from US and UK builds' "
            "telemetry: read runs from the collector or saved run documents, "
            "merge each completed stage's reading, print what moved and "
            "rewrite the model."
        )
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="The model file to refresh; the packaged model by default.",
    )
    parser.add_argument(
        "--run-file",
        type=Path,
        action="append",
        default=[],
        help=(
            "A saved run document (what the collector's GET /v2/runs/{run_id} "
            "returns). Repeatable. With run files and no --run-id, the "
            "collector is not read."
        ),
    )
    parser.add_argument(
        "--run-id",
        action="append",
        default=[],
        help="Read this run from the collector. Repeatable.",
    )
    parser.add_argument(
        "--collector-url",
        default=None,
        help=f"The collector's address; ${URL_VARIABLE} by default.",
    )
    parser.add_argument(
        "--since",
        default=None,
        help=(
            "Read the collector's US and UK runs that started at or after "
            "this ISO 8601 time; by default, for each country, the start of "
            "the newest run of that country the model has read (every run of "
            "the country when it has read none)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would change and write nothing.",
    )
    return parser.parse_args(argv)


def _instant(text: str, what: str) -> datetime:
    try:
        instant = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise _RefreshError(f"{what} {text!r} is not an ISO 8601 time") from None
    if instant.tzinfo is None:
        raise _RefreshError(f"{what} {text!r} names no time zone")
    return instant


class _Collector:
    """The collector's read API, with the read token on every request."""

    def __init__(self, url: str, token: str) -> None:
        self._url = url.rstrip("/")
        self._token = token

    def get(self, path: str) -> object:
        target = path.split("?")[0]
        opener = build_opener(_NoRedirects)
        try:
            request = Request(
                f"{self._url}{path}",
                headers={TOKEN_HEADER: self._token, "Accept": "application/json"},
            )
            with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                body = response.read()
        except HTTPError as error:
            raise _RefreshError(
                f"the collector answered {error.code} ({error.reason}) to GET {target}"
            ) from None
        except URLError as error:
            raise _RefreshError(
                f"the collector could not be reached for GET {target}: {error.reason}"
            ) from None
        except (OSError, HTTPException) as error:
            # A connection reset, closed without an answer, or timed out
            # while the answer was read.
            raise _RefreshError(
                f"the collector's connection failed during GET {target}: "
                f"{type(error).__name__}: {error}"
            ) from None
        except ValueError as error:
            # The request could not be built or sent. The error's text can
            # hold a header's value, the read token's among them, so it is
            # left out.
            raise _RefreshError(
                f"the request GET {target} could not be sent ({type(error).__name__})"
            ) from None
        try:
            return json.loads(body.decode("utf-8"))
        except ValueError as error:
            raise _RefreshError(
                f"the collector's answer to GET {target} is not JSON: {error}"
            ) from None

    def runs_since(
        self, country: str, since: datetime | None
    ) -> Iterator[tuple[datetime, str]]:
        """The start and ID of each of ``country``'s runs that started at or
        after ``since``, as the collector lists them (newest first). Listing
        stops after a page whose runs all started before ``since``."""
        before: str | None = None
        while True:
            query: dict[str, object] = {"country": country, "limit": PAGE_SIZE}
            if before is not None:
                query["before"] = before
            page = self.get(f"/v2/runs?{urlencode(query)}")
            if not isinstance(page, dict) or not isinstance(page.get("runs"), list):
                raise _RefreshError("the collector's run list is not one")
            recent = 0
            for summary in page["runs"]:
                run_id = summary.get("run_id") if isinstance(summary, dict) else None
                started_at = summary.get("started_at") if run_id else None
                if not isinstance(run_id, str) or not isinstance(started_at, str):
                    raise _RefreshError(f"the collector listed a run as {summary!r}")
                instant = _instant(started_at, run_id)
                if since is None or instant >= since:
                    recent += 1
                    yield instant, run_id
            before = page.get("next_before")
            if not recent or not isinstance(before, str) or not before:
                return

    def run(self, run_id: str) -> object:
        return self.get(f"/v2/runs/{quote(run_id, safe='')}")


def _names_a_host(url: str) -> bool:
    """Whether ``url`` is an http:// or https:// address that names a host,
    and a port number if it gives a port.

    Python's HTTP client connects to an empty host name, which resolves to
    this machine, so an address without one would send the read token there.
    """
    try:
        parts = urlsplit(url)
        # Reading the port raises ValueError for one that is not a number.
        return (
            parts.scheme in ("http", "https")
            and bool(parts.hostname)
            and parts.port != 0
        )
    except ValueError:
        return False


def _collector(args: argparse.Namespace) -> _Collector:
    url = args.collector_url or os.environ.get(URL_VARIABLE, "")
    if not url:
        raise _UsageError(
            f"give --collector-url or set {URL_VARIABLE} to read the collector, "
            "or pass --run-file"
        )
    if not _names_a_host(url):
        raise _UsageError(
            f"the collector's address (--collector-url or {URL_VARIABLE}) starts "
            "with http:// or https:// and names a host, with a port number if "
            "it gives a port"
        )
    token = os.environ.get(TOKEN_VARIABLE, "")
    if not token:
        raise _UsageError(
            f"set {TOKEN_VARIABLE} to the collector's read token to read the collector"
        )
    if not all("!" <= character <= "~" for character in token):
        # A token is visible ASCII. Python's HTTP client refuses white space
        # or a control character in a header with a message that holds the
        # value, and cannot send a character outside Latin-1; the token is
        # never printed.
        raise _UsageError(
            f"{TOKEN_VARIABLE} holds white space, a control character or a "
            "character outside ASCII, often a line break copied with the "
            "token; set it to the token alone (its value is not printed)"
        )
    return _Collector(url, token)


def _since(
    args: argparse.Namespace, model: StageCostModel
) -> dict[str, datetime | None]:
    """Each country's earliest start of a run to read: ``--since``, or the
    start of the newest run of that country the model has read."""
    if args.since is not None:
        since = _instant(args.since, "--since")
        return dict.fromkeys(COUNTRIES, since)
    starts: dict[str, datetime | None] = {}
    for country in COUNTRIES:
        newest = model.newest_run_started_at(
            household_recipe=country == UK_COUNTRY_CODE
        )
        starts[country] = (
            None
            if newest is None
            else _instant(newest, f"the model's newest {country} run")
        )
    return starts


def _listed_run_ids(
    collector: _Collector, since: dict[str, datetime | None]
) -> list[str]:
    """Each country's runs since its start, newest first across both."""
    runs = [
        listed
        for country in COUNTRIES
        for listed in collector.runs_since(country, since[country])
    ]
    runs.sort(key=lambda listed: listed[0], reverse=True)
    return list(dict.fromkeys(run_id for _, run_id in runs))


def _documents(
    args: argparse.Namespace, since: dict[str, datetime | None]
) -> Iterator[object]:
    for path in args.run_file:
        try:
            yield json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _RefreshError(
                f"the run file {path} cannot be read: {error}"
            ) from None
    if args.run_file and not args.run_id:
        return
    collector = _collector(args)
    run_ids = args.run_id or _listed_run_ids(collector, since)
    for run_id in run_ids:
        yield collector.run(run_id)


def _value(figure: Figure | None, name: str) -> str:
    if figure is None:
        return "none"
    if name.endswith("_peak"):
        return f"{figure.value / 2**30:.2f} GiB {figure.measure}"
    return f"{figure.value:,.1f} s"


def _change_line(change: FigureChange) -> str:
    after = change.after
    run = "no kept reading measures it" if after is None else f"run {after.run_id}"
    return (
        f"  {change.key.describe()}: {change.figure} "
        f"{_value(change.before, change.figure)} -> "
        f"{_value(after, change.figure)} ({run})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        model = load_stage_cost_model(args.model)
    except StageCostModelError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    try:
        since = _since(args, model)
        readings: list[KeyedReading] = []
        runs_read = 0
        for document in _documents(args, since):
            result = readings_from_run(document if isinstance(document, dict) else {})
            runs_read += 1
            if result.skipped is not None:
                print(f"{result.run_id or 'a run'}: skipped: {result.skipped}")
                continue
            print(f"{result.run_id}: {len(result.readings)} stage readings")
            readings.extend(result.readings)
            run_record = document.get("run") if isinstance(document, dict) else None
            if isinstance(run_record, dict) and run_record.get("status") == "running":
                print(
                    f"{result.run_id}: the collector lists it as running; its "
                    "stages that end later are read again only while no run "
                    "of its country the model holds started after it, or when "
                    "named with --run-id"
                )
    except _UsageError as error:
        print(f"error: {error}; the model is unchanged.", file=sys.stderr)
        return 2
    except _RefreshError as error:
        print(f"error: {error}; the model is unchanged.", file=sys.stderr)
        return 1
    try:
        merged, changes = merge_readings(model, readings)
    except StageCostModelError as error:
        print(f"error: {error}; the model is unchanged.", file=sys.stderr)
        return 1
    if changes:
        print(f"{len(changes)} figures changed:")
        for change in changes:
            print(_change_line(change))
    else:
        print("No figure changed.")
    if model_text(merged) == model_text(model):
        print(f"{args.model} is unchanged ({runs_read} runs read).")
        return 0
    if args.dry_run:
        print(f"Dry run: {args.model} not written ({runs_read} runs read).")
        return 0
    write_stage_cost_model(merged, args.model)
    print(f"Wrote {args.model} ({runs_read} runs read); review and commit it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The separate Chronicle pin for the opt-in New York DTF place shares."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
from importlib.resources import files
from pathlib import Path

import pytest

from microcosm.build.us_runtime import chronicle_feed
from microcosm.build.us_runtime.chronicle_feed import (
    US_CHRONICLE_COUNTY_FACTS_SCOPE_RESOURCE,
    US_CHRONICLE_FEED_SCOPE_RESOURCE,
    US_CHRONICLE_NY_PLACE_SHARE_FACTS_SCOPE_RESOURCE,
    load_us_chronicle_ny_place_share_facts_pin,
)
from microcosm.build.us_runtime.ny_place_share_facts import load_ny_place_share_facts
from test_support.paths import paths_for

_RECORD_SET_PREFIX = "ny_dtf.ty2024.pit_summary_dataset_2.full_year_resident."


def test_the_new_york_place_share_pin_names_the_dc974d9e_build() -> None:
    pin = load_us_chronicle_ny_place_share_facts_pin()
    assert pin.scope == "us_ny_place_share_facts"
    assert pin.is_bare_feed
    assert pin.source_commit == "dc974d9e857ab5133e7d5e226276b617033c8fc8"
    assert pin.fact_row_count == 992
    assert pin.facts_sha256 == (
        "cea379f20753d901c29001795d618cc3377bece6ae1bb97ae5e553852591b4e6"
    )
    assert pin.scope_sha256 == (
        "a6ff49ddcd195759313b618d56576428197cec6fdbe1d0eefc8d349cc5b52136"
    )
    assert pin.consumer_fact_schema_versions == ("chronicle.consumer_fact.v5",)
    assert pin.consumer_fact_schema_sha256 == (
        "acd33a091cd8d192be5d264e3e94c13e00afb6fd1972e57d4576ac55a54f6970"
    )


def test_a_place_share_pin_naming_a_consumer_artifact_is_refused(monkeypatch) -> None:
    load_pin = chronicle_feed._load_pin
    monkeypatch.setattr(
        chronicle_feed,
        "_load_pin",
        lambda *args, **kwargs: dataclasses.replace(
            load_pin(*args, **kwargs), manifest_sha256="a" * 64
        ),
    )
    with pytest.raises(ValueError, match="must pin a bare facts file"):
        load_us_chronicle_ny_place_share_facts_pin()


def _builder():
    path = paths_for("microcosm-build").repository / "tools/build_us_chronicle_feed.py"
    spec = importlib.util.spec_from_file_location("build_us_chronicle_feed", path)
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def _scope(builder, resource: str):
    return builder.load_scope(files("microcosm.build.us").joinpath(resource))


def test_the_place_share_scope_shares_no_pair_with_the_other_two() -> None:
    builder = _builder()
    place_shares = set(
        _scope(builder, US_CHRONICLE_NY_PLACE_SHARE_FACTS_SCOPE_RESOURCE)["pairs"]
    )
    for resource in (
        US_CHRONICLE_FEED_SCOPE_RESOURCE,
        US_CHRONICLE_COUNTY_FACTS_SCOPE_RESOURCE,
    ):
        assert place_shares.isdisjoint(_scope(builder, resource)["pairs"])


def test_the_feed_builder_accepts_the_new_york_place_share_scope() -> None:
    builder = _builder()
    scope = _scope(builder, US_CHRONICLE_NY_PLACE_SHARE_FACTS_SCOPE_RESOURCE)
    pin = load_us_chronicle_ny_place_share_facts_pin()
    assert scope["commit"] == pin.source_commit
    assert scope["raw"]["pair_count"] == 4
    assert set(scope["pairs"]) == {
        (_RECORD_SET_PREFIX + band, "tax_year", "2024")
        for band in (
            "200000_to_249999",
            "250000_to_499999",
            "500000_to_999999",
            "1000000_and_over",
        )
    }


def _write_facts(path: Path, *lines: str):
    payload = ("\n".join(lines) + "\n").encode()
    path.write_bytes(payload)
    return dataclasses.replace(
        load_us_chronicle_ny_place_share_facts_pin(),
        facts_sha256=hashlib.sha256(payload).hexdigest(),
        fact_row_count=len(lines),
    )


@pytest.mark.parametrize("failure", ["SHA-256", "rows"])
def test_the_loader_checks_the_hash_and_row_count_before_decoding(tmp_path, failure):
    path = tmp_path / "ny-dtf.jsonl"
    pin = _write_facts(path, "invalid JSON")
    if failure == "SHA-256":
        pin = dataclasses.replace(pin, facts_sha256="0" * 64)
    else:
        pin = dataclasses.replace(pin, fact_row_count=2)
    with pytest.raises(ValueError, match=failure):
        load_ny_place_share_facts(path, pin=pin)


def _row(**changes) -> str:
    return json.dumps(
        {
            "schema_version": "chronicle.consumer_fact.v5",
            "layout": {"record_set_id": _RECORD_SET_PREFIX + "200000_to_249999"},
            "period": {"type": "tax_year", "value": 2024},
            **changes,
        }
    )


@pytest.mark.parametrize(
    ("bad_line", "error"),
    [
        (_row(period={"type": "tax_year", "value": 2023}), "outside the pinned scope"),
        (_row(schema_version="chronicle.consumer_fact.v0"), "unpinned row contract"),
        ("invalid JSON", "Expecting value"),
    ],
    ids=["outside-scope", "unpinned-schema", "malformed-row"],
)
def test_the_loader_refuses_a_bad_row_between_good_ones(tmp_path, bad_line, error):
    path = tmp_path / "ny-dtf.jsonl"
    pin = _write_facts(path, _row(), bad_line, _row())
    with pytest.raises(ValueError, match=f"row 2: {error}"):
        load_ny_place_share_facts(path, pin=pin)


def test_the_receipt_names_the_file_its_count_and_the_pin(tmp_path) -> None:
    path = tmp_path / "ny-dtf.jsonl"
    pin = _write_facts(path, _row(), _row())
    rows, receipt = load_ny_place_share_facts(path, pin=pin)
    assert len(rows) == 2
    assert receipt == {
        "path": str(path.resolve()),
        "facts_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "row_count": 2,
        "pin": pin.to_dict(),
    }
    json.dumps(receipt)


def test_blank_lines_are_hashed_but_not_counted_or_parsed(tmp_path) -> None:
    path = tmp_path / "ny-dtf.jsonl"
    line = _row().encode() + b"\n"
    payload = b"\n" + line + b"   \n" + line + b"\t\n"
    path.write_bytes(payload)
    pin = dataclasses.replace(
        load_us_chronicle_ny_place_share_facts_pin(),
        facts_sha256=hashlib.sha256(payload).hexdigest(),
        fact_row_count=2,
    )
    rows, receipt = load_ny_place_share_facts(path, pin=pin)
    assert len(rows) == 2 and receipt["row_count"] == 2
    assert receipt["facts_sha256"] == hashlib.sha256(payload).hexdigest()
    # Counting the blank lines would name five rows, not the pin's two.
    with pytest.raises(ValueError, match="has 2 rows; the pin names 5"):
        load_ny_place_share_facts(path, pin=dataclasses.replace(pin, fact_row_count=5))

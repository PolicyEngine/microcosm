"""The separate Chronicle pin for the opt-in New York DTF place shares."""

import dataclasses
import hashlib
import importlib.util
import json
from importlib.resources import files

import pytest

from microcosm.build.us_runtime import chronicle_feed
from microcosm.build.us_runtime.ny_place_share_facts import (
    NY_SCOPE,
    load_ny_place_share_facts,
    load_us_chronicle_ny_place_share_facts_pin,
)
from test_support.paths import paths_for

_PREFIX = "ny_dtf.ty2024.pit_summary_dataset_2.full_year_resident."


def test_ny_pin_dependency_on_main_and_county_feeds():
    main = chronicle_feed.load_us_chronicle_feed()
    county = chronicle_feed.load_us_chronicle_county_facts_pin()
    ny = load_us_chronicle_ny_place_share_facts_pin()
    assert (main.source_commit, county.source_commit, ny.source_commit) == (
        "54378082153bd53c80a3edb230e3bab53cd5372d",
        "54378082153bd53c80a3edb230e3bab53cd5372d",
        "dc974d9e857ab5133e7d5e226276b617033c8fc8",
    ), "Review the separate New York place-share pin when the feed changes."
    for pin in (main, county, ny):
        assert pin.consumer_fact_schema_versions == ("chronicle.consumer_fact.v5",)
        assert pin.consumer_fact_schema_sha256 == (
            "acd33a091cd8d192be5d264e3e94c13e00afb6fd1972e57d4576ac55a54f6970"
        )
    assert ny.is_bare_feed
    assert ny.fact_row_count == 992
    assert ny.facts_sha256 == (
        "cea379f20753d901c29001795d618cc3377bece6ae1bb97ae5e553852591b4e6"
    )
    assert ny.scope_sha256 == (
        "a6ff49ddcd195759313b618d56576428197cec6fdbe1d0eefc8d349cc5b52136"
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"manifest_sha256": "a" * 64}, "must pin a bare facts file"),
        ({"source_commit": "a" * 40}, "must name the same commit"),
    ],
)
def test_ny_pin_refuses_artifacts_and_scope_drift(monkeypatch, changes, message):
    load_pin = chronicle_feed._load_pin
    monkeypatch.setattr(
        chronicle_feed,
        "_load_pin",
        lambda *args, **kwargs: dataclasses.replace(
            load_pin(*args, **kwargs), **changes
        ),
    )
    with pytest.raises(ValueError, match=message):
        load_us_chronicle_ny_place_share_facts_pin()


def test_feed_builder_accepts_disjoint_ny_scope():
    path = paths_for("microcosm-build").repository / "tools/build_us_chronicle_feed.py"
    spec = importlib.util.spec_from_file_location("build_us_chronicle_feed", path)
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    directory = files("microcosm.build.us")
    scope = builder.load_scope(directory.joinpath(NY_SCOPE))
    assert scope["commit"] == load_us_chronicle_ny_place_share_facts_pin().source_commit
    pairs = set(scope["pairs"])
    assert pairs == {
        (_PREFIX + band, "tax_year", "2024")
        for band in (
            "200000_to_249999",
            "250000_to_499999",
            "500000_to_999999",
            "1000000_and_over",
        )
    }
    for resource in (
        chronicle_feed.US_CHRONICLE_FEED_SCOPE_RESOURCE,
        chronicle_feed.US_CHRONICLE_COUNTY_FACTS_SCOPE_RESOURCE,
    ):
        other = builder.load_scope(directory.joinpath(resource))
        assert pairs.isdisjoint(other["pairs"])


def _row(**changes):
    return json.dumps(
        {
            "schema_version": "chronicle.consumer_fact.v5",
            "layout": {"record_set_id": _PREFIX + "200000_to_249999"},
            "period": {"type": "tax_year", "value": 2024},
            **changes,
        }
    )


def _facts(path, *lines):
    payload = ("\n".join(lines) + "\n").encode()
    path.write_bytes(payload)
    return dataclasses.replace(
        load_us_chronicle_ny_place_share_facts_pin(),
        facts_sha256=hashlib.sha256(payload).hexdigest(),
        fact_row_count=sum(bool(line.strip()) for line in lines),
    )


@pytest.mark.parametrize(
    ("changes", "error"),
    [({"facts_sha256": "0" * 64}, "SHA-256"), ({"fact_row_count": 2}, "rows")],
)
def test_ny_loader_checks_digest_and_count_before_parsing(tmp_path, changes, error):
    path = tmp_path / "facts.jsonl"
    pin = dataclasses.replace(_facts(path, "invalid JSON"), **changes)
    with pytest.raises(ValueError, match=error):
        load_ny_place_share_facts(path, pin=pin)


@pytest.mark.parametrize(
    ("bad_line", "error"),
    [
        (_row(period={"type": "tax_year", "value": 2023}), "outside the pinned scope"),
        (_row(schema_version="chronicle.consumer_fact.v0"), "unpinned row contract"),
        ("invalid JSON", "Expecting value"),
    ],
    ids=["outside-scope", "unpinned-schema", "malformed-row"],
)
def test_ny_loader_refuses_a_bad_row_between_good_ones(tmp_path, bad_line, error):
    path = tmp_path / "facts.jsonl"
    pin = _facts(path, _row(), bad_line, _row())
    with pytest.raises(ValueError, match=f"row 2: {error}"):
        load_ny_place_share_facts(path, pin=pin)


def test_ny_receipt_hashes_blank_lines_without_counting_them(tmp_path):
    path = tmp_path / "facts.jsonl"
    pin = _facts(path, "", _row(), "   ", _row(), "\t")
    rows, receipt = load_ny_place_share_facts(path, pin=pin)
    assert len(rows) == 2
    assert receipt == {
        "path": str(path.resolve()),
        "facts_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "row_count": 2,
        "pin": pin.to_dict(),
    }
    json.dumps(receipt)

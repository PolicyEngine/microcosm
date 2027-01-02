"""Belgian tax schedules, exact-year lookups and Chronicle input checks."""

import hashlib
import json
from collections import Counter
from decimal import Decimal

import pytest

from test_support.paths import paths_for
from tools import build_be_additional_tax_rates as builder

BE = paths_for("microcosm-build").package / "src/microcosm/build/be"


@pytest.fixture(scope="module")
def document():
    return json.loads((BE / "additional_tax_rates.json").read_bytes())


def test_communal_schedule_and_provenance(document):
    assert document["schema_version"] == 1
    assert document["country"] == "be"
    assert document["unit"] == "percent"
    (schedule,) = document["communal"]
    assert (schedule["income_year"], schedule["assessment_year"]) == (2025, 2026)
    feed = json.loads((BE / "chronicle_feed.json").read_bytes())
    assert schedule["source"] == {
        "url": "https://fin.belgium.be/sites/default/files/media/documents/municipal-tax-rate-2026.pdf",
        "source_sha256": "84fd75218ac34f343134dcdcd77272022479a55394ad829975c117c53bf3946a",
        "consumer_facts_sha256": feed["facts_sha256"],
        "record_set_spec_id": "spf_finances.municipal_pit_surcharge.income_year2025.by_commune_nis2025.v1",
        "extracted_at": "2026-10-23",
    }
    rows = schedule["rows"]
    support = json.loads((BE / "transport_atomic_geography_support.json").read_bytes())
    codes = {row["codes"]["commune_nis"] for row in support["rows"]}
    assert [row["commune_nis"] for row in rows] == sorted(codes)
    assert len(rows) == len({row["aggregate_fact_key"] for row in rows}) == 565
    assert all(isinstance(row["rate"], str) for row in rows)


def test_published_communal_percentages(document):
    rows = document["communal"][0]["rows"]
    rates = {row["commune_nis"]: Decimal(row["rate"]) for row in rows}
    counts = Counter(rates.values())
    assert len(counts) == 36
    assert sum(rates.values()) == Decimal("4263")
    assert min(counts) == 0 and counts[0] == 1
    assert max(counts) == 9 and counts[9] == 1
    assert counts.most_common(1) == [(Decimal("8"), 126)]
    expected = {
        "31043": ("Knokke-Heist", "0"),
        "33016": ("Mesen", "9"),
        "11002": ("Antwerpen", "7"),
        "21004": ("Bruxelles", "4.9"),
        "44021": ("Gent", "6.5"),
        "62063": ("Liège", "8"),
        "63023": ("Eupen", "8"),
        "41002": ("Aalst", "7.5"),
    }
    assert {
        row["commune_nis"]: (row["name"], row["rate"])
        for row in rows
        if row["commune_nis"] in expected
    } == expected


def test_communal_fractions_require_the_income_year(document):
    rates = builder.communal_rates(document, 2025)
    assert len(rates) == 565
    assert rates["21004"] == Decimal("0.049")
    with pytest.raises(ValueError, match="2026.*2025"):
        builder.communal_rates(document, 2026)


def test_regional_fractions_are_bounded_by_source_coverage(document):
    expected = {"BE1": "0.32591", "BE2": "0.33257", "BE3": "0.33257"}
    assert document["regional"] == builder.REGIONAL
    assert [row["region_nuts1"] for row in document["regional"]] == sorted(expected)
    for row in document["regional"]:
        region = row["region_nuts1"]
        assert (row["first_income_year"], row["last_income_year"]) == (2017, 2026)
        assert row["inferred"]
        for source in row["sources"]:
            assert source["article"] and source["read_as"]
            assert source["read_at"] == "2026-12-22"
        for year in (2017, 2025, 2026):
            assert builder.regional_rate(document, region, year) == Decimal(
                expected[region]
            )
        for year in (2016, 2027):
            with pytest.raises(ValueError, match=f"{region}.*{year}.*2017-2026"):
                builder.regional_rate(document, region, year)
    with pytest.raises(ValueError, match="BE2.*2025.*none"):
        builder.regional_rate({"regional": []}, "BE2", 2025)


def test_transport_nodes_do_not_reference_the_additional_tax_rates_resource():
    graph = json.loads((BE / "transport_graph.json").read_bytes())
    assert "additional_tax_rates" not in json.dumps(graph["nodes"])


@pytest.fixture
def fact():
    return {
        "layout": {"record_set_spec_id": builder.RECORD_SET},
        "observed_measure": {"unit": "percent"},
        "period": {"type": "tax_year", "value": 2025},
        "assertion": "observation",
        "geography": {"id": "21004", "name": "Bruxelles", "vintage": "nis_2025"},
        "aggregate_fact_key": "test-key",
        "value": 4.9,
        "source": {
            "url": "example",
            "source_sha256": "test",
            "extracted_at": "2026-10-23",
        },
    }


@pytest.fixture
def feed(tmp_path, monkeypatch):
    """Pin each tiny input so a semantic failure cannot pass on a hash mismatch.

    A fact given as a string is written as is, to control its number spelling.
    """
    monkeypatch.setattr(builder, "BE", tmp_path)
    support = {"rows": [{"codes": {"commune_nis": "21004"}}]}
    (tmp_path / "transport_atomic_geography_support.json").write_text(
        json.dumps(support)
    )

    def write(*facts):
        lines = [row if isinstance(row, str) else json.dumps(row) for row in facts]
        data = "".join(line + "\n" for line in lines).encode()
        path = tmp_path / "facts.jsonl"
        path.write_bytes(data)
        pin = {"facts_sha256": hashlib.sha256(data).hexdigest()}
        (tmp_path / "chronicle_feed.json").write_text(json.dumps(pin))
        return path

    return write


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"observed_measure": {"unit": "fraction"}}, "unit percent"),
        ({"period": {"type": "tax_year", "value": 2026}}, "tax_year 2025"),
        ({"period": {"type": "calendar_year", "value": 2025}}, "tax_year 2025"),
        ({"assertion": "projection"}, "observation"),
        ({"geography": {"id": "21004", "vintage": "nis_2024"}}, "nis_2025"),
        ({"value": -1}, "outside"),
        ({"value": 101}, "outside"),
    ],
)
def test_refuses_invalid_fact(feed, fact, changes, reason):
    with pytest.raises(ValueError, match=reason):
        builder.generate(feed(fact | changes))


def test_refuses_duplicate_missing_and_unexpected_communes(feed, fact):
    with pytest.raises(ValueError, match="Duplicate"):
        builder.generate(feed(fact, fact | {"aggregate_fact_key": "other"}))
    with pytest.raises(ValueError, match="missing.*21004"):
        builder.generate(feed())
    other = fact | {"geography": fact["geography"] | {"id": "11001"}}
    with pytest.raises(ValueError, match="unexpected.*11001"):
        builder.generate(feed(other))


def test_refuses_shared_fact_key_and_mixed_sources(feed, fact):
    other = fact | {"geography": fact["geography"] | {"id": "11001"}}
    with pytest.raises(ValueError, match="Duplicate.*test-key"):
        builder.generate(feed(fact, other))
    other["aggregate_fact_key"] = "other"
    other["source"] = fact["source"] | {"source_sha256": "other"}
    with pytest.raises(ValueError, match="inconsistent communal rate source"):
        builder.generate(feed(fact, other))


def test_keeps_the_published_decimal_spelling(feed, fact):
    line = json.dumps(fact).replace('"value": 4.9', '"value": 7.10')
    (schedule,) = builder.generate(feed(line))["communal"]
    assert schedule["rows"][0]["rate"] == "7.10"


def test_refuses_changed_feed_even_outside_the_record_set(feed, fact):
    path = feed(fact)
    path.write_bytes(path.read_bytes() + b"{}\n")
    with pytest.raises(ValueError, match="SHA-256"):
        builder.generate(path)


def test_check_compares_bytes_without_writing(feed, fact, tmp_path):
    path = feed({"layout": {"record_set_spec_id": "unrelated"}}, fact)
    args = ["--facts", str(path)]
    output = tmp_path / "additional_tax_rates.json"
    builder.main(args)
    content = output.read_bytes()
    assert json.loads(content)["communal"][0]["rows"][0]["rate"] == "4.9"
    builder.main([*args, "--check"])
    stale = content.replace(b"\n", b"\r\n")
    output.write_bytes(stale)
    with pytest.raises(SystemExit, match="Stale"):
        builder.main([*args, "--check"])
    assert output.read_bytes() == stale

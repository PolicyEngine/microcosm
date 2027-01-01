"""State x AGI-band SOI targets from Historic Table 2 (microcosm#940).

A state's Historic Table 2 AGI band binds, from the $100k floor up, as a share
of the same state's published partition of its all-returns total: a member of
the declared partition ``historic_table_2_state_agi_bands``, under the state
total as the one call over the SOI levels leaves it (microcosm#1760,
``_state_agi_band_partitions``). The synthetic tests below pin the rule and
its invariants; the feed-gated tests check it on the pinned Chronicle feed.
"""

from __future__ import annotations

import importlib.util
import math
import random
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from microcosm.build import target_profile_coverage_gate
from microcosm.build.cross_grain import (
    CONTROL_KEY,
    FACTOR_KEY,
    PARENT_KEY,
    VALUE_BEFORE_KEY,
)
from microcosm.build.us_runtime import (
    US_FISCAL_TARGET_COVERAGE_REQUIREMENTS,
    US_FISCAL_TARGET_REFERENCES,
    compile_us_fiscal_target_registry,
)
from microcosm.build.us_runtime.cross_grain_declarations import STATE_AGI_BANDS
from microcosm.build.us_runtime.fiscal_targets import (
    US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND,
)
from microcosm.build.us_runtime.target_aging import age_us_dollar_targets
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL
from test_support.microcosm_build.us_fiscal_targets import soi_record_set_spec_id
from test_support.paths import paths_for

AGI = "us:statutes/26/62#adjusted_gross_income"
POSTAL_TO_FIPS = {postal: fips for fips, postal in US_STATE_FIPS_TO_POSTAL.items()}
FLAG = "requires_state_agi_band_rebase"
MEASURES = ("return_count", "adjusted_gross_income")

#: The ten Historic Table 2 AGI stubs, as Chronicle labels them.
BANDS: tuple[tuple[str, float | None, float | None], ...] = (
    ("under_1", None, 1),
    ("1_to_10k", 1, 10_000),
    ("10k_to_25k", 10_000, 25_000),
    ("25k_to_50k", 25_000, 50_000),
    ("50k_to_75k", 50_000, 75_000),
    ("75k_to_100k", 75_000, 100_000),
    ("100k_to_200k", 100_000, 200_000),
    ("200k_to_500k", 200_000, 500_000),
    ("500k_to_1m", 500_000, 1_000_000),
    ("1m_plus", 1_000_000, None),
)
#: The TY2022 Chronicle package publishes stubs 9 and 10 summed.
COLLAPSED_BANDS = (*BANDS[:8], ("500k_plus", 500_000, None))
BINDING_BANDS = tuple(
    band
    for band, lower, _ in BANDS
    if lower is not None and lower >= US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND
)


# --------------------------------------------------------------------------
# Synthetic Chronicle facts


def _fact_id(name: str, period: object) -> str:
    digest = sha256(f"{name}@{period}".encode()).hexdigest()[:12]
    return f"{name.replace('.', '_')[:72]}_{digest}_{period}"


def _fact(
    *,
    source_record_id: str,
    record_set_id: str,
    measure_id: str,
    value: float,
    period: int,
    geography_level: str,
    geography_id: str,
    dimensions: dict[str, str],
    groupby_dimension: str,
    groupby_value_id: str,
    constraints: list[dict[str, object]] | None = None,
    source_name: str = "irs_soi",
) -> dict[str, object]:
    fact_id = _fact_id(source_record_id, period)
    labels = {**dimensions, groupby_dimension: groupby_value_id}
    return {
        "label": f"Test label for {source_record_id}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{fact_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{fact_id}",
        "legacy_fact_key": f"ledger.fact.v1:{fact_id}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "tax_year", "value": period},
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": geography_level,
            "id": geography_id,
            "name": f"Test geography {geography_id}",
        },
        "dimensions": dict(dimensions),
        "dimension_labels": {key: f"Test dimension {key}" for key in labels},
        "dimension_value_labels": {
            key: {str(value): f"Test value {key}={value}"}
            for key, value in labels.items()
        },
        "universe_constraints": {"constraints": list(constraints or [])},
        "layout": {
            "record_set_id": record_set_id,
            # The pinned feed names the contract of each SOI record set; the
            # compile reads it to place a row on its surface.
            **(
                {"record_set_spec_id": soi_record_set_spec_id(record_set_id)}
                if source_name == "irs_soi"
                else {}
            ),
            "groupby_dimension": groupby_dimension,
            "groupby_dimension_label": f"Test dimension {groupby_dimension}",
            "groupby_value_id": groupby_value_id,
            "groupby_value_label": (
                f"Test value {groupby_dimension}={groupby_value_id}"
            ),
            "measure_id": measure_id,
        },
        "observed_measure": {
            "source_name": source_name,
            "source_table": f"{source_name} table",
            "source_measure_id": measure_id,
            "source_concept": measure_id,
            "unit": "count" if measure_id == "return_count" else "usd",
        },
        "source": {
            "source_name": source_name,
            "source_table": f"{source_name} table",
            "vintage": f"tax_year_{period}",
            "url": f"https://example.org/{fact_id}",
        },
    }


def _band_fact(
    postal: str,
    period: int,
    band: str,
    lower: float | None,
    upper: float | None,
    measure_id: str,
    value: float,
    *,
    filing_status: str = "all",
    record_set_kind: str = "state_agi",
) -> dict[str, object]:
    record_set_id = (
        f"irs_soi.ty{period}.historic_table_2.{record_set_kind}.{postal.lower()}"
    )
    constraints = []
    if upper is not None:
        constraints.append({"variable": AGI, "operator": "<", "value": upper})
    if lower is not None:
        constraints.append({"variable": AGI, "operator": ">=", "value": lower})
    geography_level, geography_id = (
        ("country", "0100000US")
        if postal == "US"
        else ("state", f"0400000US{POSTAL_TO_FIPS[postal]}")
    )
    value_id = band if filing_status == "all" else f"{filing_status}_{band}"
    return _fact(
        source_record_id=f"{record_set_id}.{value_id}.{measure_id}",
        record_set_id=record_set_id,
        measure_id=measure_id,
        value=value,
        period=period,
        geography_level=geography_level,
        geography_id=geography_id,
        dimensions={"filing_status": filing_status, "income_range": band},
        groupby_dimension=AGI,
        groupby_value_id=band,
        constraints=constraints,
    )


def _state_total_fact(
    postal: str,
    period: int,
    measure_id: str,
    value: float,
    *,
    record_set_id: str | None = None,
) -> dict[str, object]:
    record_set_id = record_set_id or (
        f"irs_soi.ty{period}.historic_table_2.state_broad.{postal.lower()}"
    )
    return _fact(
        source_record_id=f"{record_set_id}.all.{measure_id}",
        record_set_id=record_set_id,
        measure_id=measure_id,
        value=value,
        period=period,
        geography_level="state",
        geography_id=f"0400000US{POSTAL_TO_FIPS[postal]}",
        dimensions={"filing_status": "all", "income_range": "all"},
        groupby_dimension="state",
        groupby_value_id="all",
    )


def _partition(
    postal: str,
    period: int,
    values: dict[str, tuple[float, float]],
    *,
    bands=BANDS,
) -> list[dict[str, object]]:
    """One state's band facts: ``values[band] = (returns, agi)``."""
    facts = []
    for band, lower, upper in bands:
        returns, agi = values[band]
        facts.append(
            _band_fact(postal, period, band, lower, upper, "return_count", returns)
        )
        facts.append(
            _band_fact(postal, period, band, lower, upper, "adjusted_gross_income", agi)
        )
    return facts


def _totals(postal: str, period: int, returns: float, agi: float) -> list[dict]:
    return [
        _state_total_fact(postal, period, "return_count", returns),
        _state_total_fact(postal, period, "adjusted_gross_income", agi),
    ]


#: Colorado's published TY2023 cells (23in55cmcsv.csv, sha256 d1f7c890...668f,
#: AGI_STUB 1-10: N1 and A00100 x 1000, AGI in dollars).
CO_2023 = {
    "under_1": (52_560, -2_879_696_000),
    "1_to_10k": (315_840, 1_452_173_000),
    "10k_to_25k": (397_560, 6_852_985_000),
    "25k_to_50k": (630_840, 23_652_280_000),
    "50k_to_75k": (480_120, 29_575_755_000),
    "75k_to_100k": (317_240, 27_490_269_000),
    "100k_to_200k": (581_520, 81_135_957_000),
    "200k_to_500k": (257_510, 74_198_170_000),
    "500k_to_1m": (38_030, 25_370_899_000),
    "1m_plus": (15_610, 47_266_883_000),
}
#: Colorado's published TY2023 all-returns total (AGI_STUB 0).
CO_2023_TOTAL_RETURNS = 3_086_830
CO_2023_TOTAL_AGI = 314_115_675_000
#: Colorado's TY2022 all-returns totals (22in55cmcsv.csv, AGI_STUB 0).
CO_2022_TOTAL_RETURNS = 2_972_380
CO_2022_TOTAL_AGI = 297_676_269_000


def test_colorado_fixture_adds_up_to_the_published_state_total() -> None:
    """Guards the fixture itself: its ten cells sum to the file's stub 0."""
    assert sum(returns for returns, _ in CO_2023.values()) == CO_2023_TOTAL_RETURNS
    assert sum(agi for _, agi in CO_2023.values()) == CO_2023_TOTAL_AGI


def _reference_fact(reference, value: float) -> dict[str, object]:
    selector = dict(reference.ledger_selector)
    source_name = str(selector.get("source_name") or reference.family)
    measure_id = str(
        selector.get("source_measure_id")
        or selector.get("layout_measure_id")
        or reference.measure
        or reference.name
    )
    period = selector.get("period_value") or reference.period
    fact_id = _fact_id(reference.name, period)
    return {
        "label": f"Test label for {reference.name}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{fact_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{fact_id}",
        "legacy_fact_key": f"ledger.fact.v1:{fact_id}",
        "lineage": {
            "source_record_id": reference.ledger_source_record_id
            or f"source.record:{fact_id}"
        },
        "value": value,
        "period": {
            "type": str(selector.get("period_type") or "tax_year"),
            "value": period,
        },
        "entity": {"name": str(selector.get("entity_name") or reference.entity)},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": str(selector.get("geography_level") or "country"),
            "id": str(selector.get("geography_id") or "0100000US"),
            "name": "Test geography",
        },
        "dimensions": dict(selector.get("dimensions") or {}),
        "layout": {
            "record_set_id": str(
                selector.get("layout_record_set_id") or f"{source_name}.record_set"
            ),
            "groupby_dimension": str(selector.get("layout_groupby_dimension") or ""),
            "groupby_value_id": str(selector.get("layout_groupby_value_id") or "all"),
            "measure_id": measure_id,
        },
        "observed_measure": {
            "source_name": source_name,
            "source_table": str(selector.get("source_table") or f"{source_name} t"),
            "source_measure_id": measure_id,
            "source_concept": str(selector.get("source_concept") or measure_id),
            "unit": "usd",
        },
        "source": {
            "source_name": source_name,
            "source_table": str(selector.get("source_table") or f"{source_name} t"),
            "vintage": str(period),
            "url": f"https://example.org/{fact_id}",
        },
    }


def _packaged_reference_facts() -> list[dict[str, object]]:
    return [
        _reference_fact(reference, value=index + 1)
        for index, reference in enumerate(US_FISCAL_TARGET_REFERENCES)
    ]


def _compile(facts, *, target_period: int = 2024):
    return compile_us_fiscal_target_registry(
        [*_packaged_reference_facts(), *facts],
        target_period=target_period,
        allow_unaged_dollar_targets=True,
    )


def _band_specs(registry) -> dict[str, object]:
    return {
        spec.name: spec for spec in registry.specs if spec.metadata.get(FLAG) == "true"
    }


def _cbo_agi_fact(period: int, value: float) -> dict[str, object]:
    record_set_id = (
        f"cbo.revenue_projection.ty{period}.income_by_source.adjusted_gross_income"
    )
    fact = _fact(
        source_record_id=f"{record_set_id}.projected_amount",
        record_set_id=record_set_id,
        measure_id="projected_amount",
        value=value,
        period=period,
        geography_level="country",
        geography_id="0100000US",
        dimensions={},
        groupby_dimension="cbo.income_source",
        groupby_value_id="adjusted_gross_income",
        source_name="cbo",
    )
    fact["assertion"] = "source_projection"
    fact["observed_measure"]["source_concept"] = "cbo.adjusted_gross_income"
    fact["observed_measure"]["unit"] = "usd"
    return fact


def _co_name(band: str, measure_id: str, period: int = 2023) -> str:
    return f"irs_soi.ty{period}.historic_table_2.state_agi.co.{band}.{measure_id}"


def _co_share(band: str, measure_id: str) -> float:
    """A Colorado TY2023 band over its published partition."""

    column = MEASURES.index(measure_id)
    return CO_2023[band][column] / sum(values[column] for values in CO_2023.values())


# --------------------------------------------------------------------------
# The rule


def test_state_bands_bind_as_shares_of_the_bound_state_total() -> None:
    """TY2023 Colorado bands against the TY2022 state total that binds: each
    binding band is a member of the state's partition, parent x band /
    partition, landed at the parent's period, with its parent and factor in
    its metadata."""
    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )
    bands = _band_specs(registry)

    assert set(bands) == {
        _co_name(band, measure) for band in BINDING_BANDS for measure in MEASURES
    }
    for measure, control, column in (
        ("return_count", CO_2022_TOTAL_RETURNS, 0),
        ("adjusted_gross_income", CO_2022_TOTAL_AGI, 1),
    ):
        partition = sum(values[column] for values in CO_2023.values())
        for band in BINDING_BANDS:
            spec = bands[_co_name(band, measure)]
            share = CO_2023[band][column] / partition
            assert spec.value == pytest.approx(control * share, rel=1e-12)
            assert spec.metadata["state_fips"] == "08"
            assert spec.metadata["uprating_from_period"] == "2023"
            assert spec.metadata["uprating_to_period"] == "2022"
            parent = f"irs_soi.ty2022.historic_table_2.state_broad.co.all.{measure}"
            assert spec.metadata["uprating_index"] == STATE_AGI_BANDS
            assert spec.metadata["uprating_index_source_record_id"] == parent
            assert spec.metadata[PARENT_KEY] == parent
            assert spec.metadata[CONTROL_KEY].startswith(f"{STATE_AGI_BANDS}#")
            assert float(spec.metadata[VALUE_BEFORE_KEY]) == CO_2023[band][column]
            assert float(spec.metadata["uprating_factor"]) == pytest.approx(
                control / partition, rel=1e-12
            )
            assert spec.metadata["uprating_factor"] == spec.metadata[FACTOR_KEY]
    top = bands[_co_name("1m_plus", "adjusted_gross_income")]
    assert top.metadata["agi_lower_bound"] == "1000000.0"
    assert top.metadata["agi_upper_bound"] == "inf"
    assert top.metadata["measure_mode"] == "sum"
    assert bands[_co_name("1m_plus", "return_count")].metadata["measure_mode"] == (
        "indicator_sum"
    )


def test_bands_below_the_floor_and_non_state_rows_never_bind() -> None:
    """The $100k floor is inclusive; national HT2 bands (Table 1.1 owns the
    national shape), filing-status slices and other HT2 state tables stay
    refused across periods."""
    us_bands = [
        _band_fact("US", 2023, band, lower, upper, measure, 1_000.0)
        for band, lower, upper in BANDS
        for measure in MEASURES
    ]
    single_filers = [
        _band_fact(
            "CO", 2023, band, lower, upper, measure, 1_000.0, filing_status="single"
        )
        for band, lower, upper in BANDS
        for measure in MEASURES
    ]
    other_table = [
        _band_fact(
            "CO", 2023, band, lower, upper, measure, 1_000.0, record_set_kind="state_x"
        )
        for band, lower, upper in BANDS
        for measure in MEASURES
    ]
    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
            *us_bands,
            *single_filers,
            *other_table,
        ]
    )
    names = {spec.name for spec in registry.specs}

    assert {name for name in names if ".state_agi.co." in name} == {
        _co_name(band, measure) for band in BINDING_BANDS for measure in MEASURES
    }
    assert _co_name("100k_to_200k", "return_count") in names
    assert _co_name("75k_to_100k", "return_count") not in names
    assert not {name for name in names if ".historic_table_2.us." in name}
    assert not {name for name in names if ".state_x." in name}


def test_an_older_vintage_never_binds_beside_a_newer_one() -> None:
    """A collapsed TY2022 ``500k_plus`` row has no TY2023 twin, so latest-period
    selection keeps it; the pass drops it because the state's newest bands
    are TY2023. Only TY2023 bands bind, and they tile the line."""
    ty2022_values = {band: (100.0, 1_000_000.0) for band, _, _ in COLLAPSED_BANDS}
    registry = _compile(
        [
            *_partition("CO", 2022, ty2022_values, bands=COLLAPSED_BANDS),
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )
    bands = _band_specs(registry)

    assert {spec.metadata["uprating_from_period"] for spec in bands.values()} == {
        "2023"
    }
    assert not [name for name in bands if ".500k_plus." in name]
    assert len(bands) == len(BINDING_BANDS) * len(MEASURES)


def test_the_latest_vintage_binds_even_when_it_is_the_collapsed_one() -> None:
    """With only the TY2022 package the collapsed top band binds (as a share),
    and nothing below the floor does."""
    ty2022_values = {band: (100.0, 1_000_000.0) for band, _, _ in COLLAPSED_BANDS}
    registry = _compile(
        [
            *_partition("CO", 2022, ty2022_values, bands=COLLAPSED_BANDS),
            *_totals("CO", 2022, 900.0, 9_000_000.0),
        ]
    )
    bands = _band_specs(registry)

    assert {name.split(".")[5] for name in bands} == {
        "100k_to_200k",
        "200k_to_500k",
        "500k_plus",
    }
    for spec in bands.values():
        assert spec.value == pytest.approx(100.0 if "count" in spec.name else 1e6)


def test_bands_without_a_complete_partition_or_a_control_are_dropped() -> None:
    """A gap in the published partition, or no state total to rebase onto,
    drops the state's bands: never an unanchored nominal level."""
    gap = dict(CO_2023)
    gapped = [
        fact
        for fact in _partition("CO", 2023, gap)
        if ".75k_to_100k." not in str(fact["lineage"]["source_record_id"])
    ]
    registry = _compile(
        [
            *gapped,
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
            *_partition("WY", 2023, CO_2023),
        ]
    )

    assert _band_specs(registry) == {}


def test_congressional_district_state_totals_never_anchor_a_state() -> None:
    """The CD file's ``<st>_total`` rows are a processing-window subset with a
    wrong vintage stamp; with only those, the bands are dropped."""
    cd_record_set = "irs_soi.ty2023.congressional_district_2022.all_returns"
    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            _state_total_fact(
                "CO", 2023, "return_count", 1.0, record_set_id=cd_record_set
            ),
            _state_total_fact(
                "CO", 2023, "adjusted_gross_income", 1.0, record_set_id=cd_record_set
            ),
        ]
    )

    assert _band_specs(registry) == {}


def test_the_control_is_the_latest_state_total_not_after_the_target() -> None:
    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2021, 1.0, 1.0),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
            *_totals("CO", 2025, 5.0, 5.0),
        ]
    )
    controls = {
        spec.metadata["uprating_index_source_record_id"]
        for spec in _band_specs(registry).values()
    }

    assert controls == {
        f"irs_soi.ty2022.historic_table_2.state_broad.co.all.{measure}"
        for measure in MEASURES
    }


def test_overlapping_bands_of_one_vintage_are_a_packaging_error() -> None:
    both_tops = [
        *_partition("CO", 2023, CO_2023),
        _band_fact("CO", 2023, "500k_plus", 500_000, None, "return_count", 53_640.0),
        *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
    ]

    with pytest.raises(ValueError, match="Overlapping state AGI bands"):
        _compile(both_tops)


def test_rebased_bands_age_with_the_state_total() -> None:
    """End to end: the AGI bands and the state AGI total take the same
    2022->2024 link, so each band stays its exact share of the aged total;
    counts never age."""
    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )
    cbo = (
        _cbo_agi_fact(2022, 14_000_000_000_000),
        _cbo_agi_fact(2023, 15_000_000_000_000),
        _cbo_agi_fact(2024, 16_000_000_000_000),
    )
    aged = {
        spec.name: spec
        for spec in age_us_dollar_targets(registry, cbo, target_period=2024).specs
    }
    link = 16 / 14
    total_agi = aged[
        "irs_soi.ty2022.historic_table_2.state_broad.co.all.adjusted_gross_income"
    ]
    total_returns = aged[
        "irs_soi.ty2022.historic_table_2.state_broad.co.all.return_count"
    ]

    assert total_agi.value == pytest.approx(CO_2022_TOTAL_AGI * link, rel=1e-12)
    assert total_returns.value == CO_2022_TOTAL_RETURNS
    for band in BINDING_BANDS:
        agi = aged[_co_name(band, "adjusted_gross_income")]
        returns = aged[_co_name(band, "return_count")]
        assert float(agi.metadata["aging_factor"]) == pytest.approx(link, rel=1e-12)
        assert agi.metadata["source_period"] == "2022"
        assert agi.value / total_agi.value == pytest.approx(
            _co_share(band, "adjusted_gross_income"), rel=1e-12
        )
        assert returns.metadata["aging_factor"] == "1"
        assert returns.value / total_returns.value == pytest.approx(
            _co_share(band, "return_count"), rel=1e-12
        )


#: The publisher concepts that the national-to-state pass holds the two
#: measures to (us/cross_grain_declarations.json).
_PAIR_CONCEPTS = {
    "return_count": "irs_soi.individual_income_tax_returns",
    "adjusted_gross_income": "irs_soi.adjusted_gross_income",
}


def _with_publisher_concept(fact: dict) -> dict:
    concept = _PAIR_CONCEPTS[fact["layout"]["measure_id"]]
    measure = {**fact["observed_measure"], "source_concept": concept}
    return {**fact, "observed_measure": measure}


def _us_total_fact(record_set_id: str, period: int, measure_id: str, value: float):
    fact = _fact(
        source_record_id=f"{record_set_id}.all.{measure_id}",
        record_set_id=record_set_id,
        measure_id=measure_id,
        value=value,
        period=period,
        geography_level="country",
        geography_id="0100000US",
        dimensions={"filing_status": "all", "income_range": "all"},
        groupby_dimension=AGI,
        groupby_value_id="all",
    )
    # The packaged reference facts give the country this label.
    fact["geography"] = {**fact["geography"], "name": "Test geography"}
    return _with_publisher_concept(fact)


def test_bands_follow_a_state_total_that_took_the_newer_national_level() -> None:
    """Decision 2 of microcosm#1760, through the whole compile. The state
    total takes the level of the newer national row before the bands are
    rebased: a band is a share of the rescaled total and lands at the
    control's period. The total of the state rows' own file stops binding.
    The state total then ages from the control's period, with its control."""
    own = {"return_count": 160_000_000.0, "adjusted_gross_income": 15.0e12}
    control = {"return_count": 164_000_000.0, "adjusted_gross_income": 16.2e12}
    state_totals = _totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI)
    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *map(_with_publisher_concept, state_totals),
            *(
                _us_total_fact("irs_soi.ty2022.historic_table_2.us", 2022, *item)
                for item in own.items()
            ),
            *(
                _us_total_fact("irs_soi.ty2023.table_1_1", 2023, *item)
                for item in control.items()
            ),
        ]
    )
    specs = {spec.name: spec for spec in registry.specs}
    bands = _band_specs(registry)
    state_name = "irs_soi.ty2022.historic_table_2.state_broad.co.all."
    for measure, published, column in (
        ("return_count", CO_2022_TOTAL_RETURNS, 0),
        ("adjusted_gross_income", CO_2022_TOTAL_AGI, 1),
    ):
        assert f"irs_soi.ty2022.historic_table_2.us.all.{measure}" not in specs
        national = specs[f"irs_soi.ty2023.table_1_1.all.{measure}"]
        assert national.value == control[measure]
        factor = control[measure] / own[measure]
        total = specs[state_name + measure]
        assert total.value == pytest.approx(published * factor, rel=1e-12)
        assert total.metadata[PARENT_KEY] == national.name
        assert total.metadata["uprating_to_period"] == "2023"
        partition = sum(values[column] for values in CO_2023.values())
        for band in BINDING_BANDS:
            spec = bands[_co_name(band, measure)]
            share = CO_2023[band][column] / partition
            assert spec.value == pytest.approx(published * factor * share, rel=1e-12)
            # The band takes its parent's period keys: the national control.
            assert spec.metadata["uprating_to_period"] == "2023"
            assert spec.metadata["uprating_index"] == f"national_control_{measure}"
            assert spec.metadata["uprating_index_source_record_id"] == national.name

    cbo = (
        _cbo_agi_fact(2022, 14_000_000_000_000),
        _cbo_agi_fact(2023, 15_000_000_000_000),
        _cbo_agi_fact(2024, 16_000_000_000_000),
    )
    aged = {
        spec.name: spec
        for spec in age_us_dollar_targets(registry, cbo, target_period=2024).specs
    }
    # One link, 2023 to 2024: the state total is at its control's period.
    link = 16 / 15
    factor = control["adjusted_gross_income"] / own["adjusted_gross_income"]
    total = aged[state_name + "adjusted_gross_income"]
    national = aged["irs_soi.ty2023.table_1_1.all.adjusted_gross_income"]
    assert float(total.metadata["aging_factor"]) == pytest.approx(link, rel=1e-12)
    assert total.value == pytest.approx(CO_2022_TOTAL_AGI * factor * link, rel=1e-12)
    assert national.value == pytest.approx(16.2e12 * link, rel=1e-12)
    for band in BINDING_BANDS:
        agi = aged[_co_name(band, "adjusted_gross_income")]
        assert agi.value / total.value == pytest.approx(
            _co_share(band, "adjusted_gross_income"), rel=1e-12
        )


def test_release_coverage_requires_both_top_tail_rows_in_each_state() -> None:
    """The release requires a $1M+ AGI row and a $1M+ count row for every one
    of the 51 states: dropping one state's row fails exactly that state's
    requirement, and another state's duplicate cannot stand in for it."""
    requirements = [
        requirement
        for requirement in US_FISCAL_TARGET_COVERAGE_REQUIREMENTS
        if requirement.requirement_id.startswith("irs_state_agi_top_tail_")
    ]
    facts = []
    for postal in sorted(POSTAL_TO_FIPS):
        facts += _partition(postal, 2023, CO_2023)
        facts += _totals(postal, 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI)
    registry = _compile(facts)

    assert len(requirements) == 51 * 2
    assert target_profile_coverage_gate(registry.specs, requirements).passed
    for measure in MEASURES:
        dropped = _co_name("1m_plus", measure)
        alabama = next(
            spec
            for spec in registry.specs
            if spec.name == _co_name("1m_plus", measure).replace(".co.", ".al.")
        )
        stand_in = {
            "name": f"{alabama.name}.copy",
            "measure": f"{alabama.name}.copy",
            "family": alabama.family,
            "metadata": dict(alabama.metadata),
        }
        result = target_profile_coverage_gate(
            [*[spec for spec in registry.specs if spec.name != dropped], stand_in],
            requirements,
        )
        assert not result.passed
        assert [failure.split(":")[0] for failure in result.failures] == [
            f"irs_state_agi_top_tail_co_{measure}"
        ]
        # A Colorado row with the right lower edge but a closed upper edge is
        # not the $1M+ band.
        colorado = next(spec for spec in registry.specs if spec.name == dropped)
        capped = {
            "name": colorado.name,
            "measure": colorado.name,
            "family": colorado.family,
            "metadata": {**colorado.metadata, "agi_upper_bound": "5000000.0"},
        }
        result = target_profile_coverage_gate(
            [*[spec for spec in registry.specs if spec.name != dropped], capped],
            requirements,
        )
        assert [failure.split(":")[0] for failure in result.failures] == [
            f"irs_state_agi_top_tail_co_{measure}"
        ]


def test_state_bands_below_the_floor_never_bind_even_in_their_own_year() -> None:
    """At a target period equal to the bands' tax year nothing is cross-period,
    so the floor itself must refuse sub-$100k state bands (and non-all filing
    statuses); binding bands still carry the rebase flag."""
    from microcosm.build.us_runtime import fiscal_targets

    for band, lower, upper in BANDS:
        for measure in MEASURES:
            fact = _band_fact("CO", 2023, band, lower, upper, measure, 1_000.0)
            reference = fiscal_targets._soi_reference_from_fact(
                fact, target_period=2023
            )
            if band in BINDING_BANDS:
                assert reference is not None, band
                assert reference.metadata[FLAG] == "true"
            else:
                assert reference is None, band
            single = _band_fact(
                "CO", 2023, band, lower, upper, measure, 1_000.0, filing_status="single"
            )
            assert (
                fiscal_targets._soi_reference_from_fact(single, target_period=2023)
                is None
            )


def test_an_incomplete_newest_vintage_falls_back_to_the_last_complete_one() -> None:
    """A TY2023 partition with a gap does not bind; the complete TY2022 bands
    do, as shares, instead of the state losing its bands."""
    ty2022_values = {band: (100.0, 1_000_000.0) for band, _, _ in COLLAPSED_BANDS}
    gapped_2023 = [
        fact
        for fact in _partition("CO", 2023, CO_2023)
        if ".75k_to_100k." not in str(fact["lineage"]["source_record_id"])
    ]
    registry = _compile(
        [
            *_partition("CO", 2022, ty2022_values, bands=COLLAPSED_BANDS),
            *gapped_2023,
            *_totals("CO", 2022, 900.0, 9_000_000.0),
        ]
    )
    bands = _band_specs(registry)

    assert bands
    assert {spec.metadata["uprating_from_period"] for spec in bands.values()} == {
        "2022"
    }
    assert {name.split(".")[5] for name in bands} == {
        "100k_to_200k",
        "200k_to_500k",
        "500k_plus",
    }


def test_reemissions_follow_the_one_fact_per_record_id_rule() -> None:
    """A partition counts an identical re-emission of a sub-floor band once,
    and refuses one record id with two different values. A binding band's own
    fact is a target fact, so the compile's one-fact-per-record-id rule
    refuses any duplicate of it, identical or not, as it does for every other
    family."""
    base = [
        *_partition("CO", 2023, CO_2023),
        *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
    ]
    sub_floor = base[0]
    assert ".under_1." in str(sub_floor["lineage"]["source_record_id"])
    registry = _compile([*base, dict(sub_floor)])
    assert len(_band_specs(registry)) == len(BINDING_BANDS) * len(MEASURES)

    with pytest.raises(ValueError, match="appears twice with different"):
        _compile([*base, {**sub_floor, "value": sub_floor["value"] + 10}])

    binding = next(
        fact
        for fact in base
        if str(fact["lineage"]["source_record_id"]).endswith("1m_plus.return_count")
    )
    with pytest.raises(ValueError, match="matched multiple Ledger facts"):
        _compile([*base, dict(binding)])


def test_bands_are_shares_of_the_state_total_the_registry_binds() -> None:
    """Two same-period Colorado totals with one selection key but different
    record ids. With different values (the second is twice the first) the
    selection refuses in either feed order: nothing says which level the
    bands follow. With one value the total of the smaller id binds in either
    feed order, and every band is a share of it, with the share it records."""
    from microcosm.build.us_runtime import fiscal_targets

    totals = _totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI)

    def restated(factor: int) -> list[dict]:
        twins = []
        for fact in totals:
            twin_id = f"{fact['lineage']['source_record_id']}_restated"
            twins.append(
                {
                    **fact,
                    "value": factor * fact["value"],
                    "lineage": {"source_record_id": twin_id},
                    "aggregate_fact_key": f"{fact['aggregate_fact_key']}_restated",
                    "semantic_fact_key": f"{fact['semantic_fact_key']}_restated",
                    "legacy_fact_key": f"{fact['legacy_fact_key']}_restated",
                }
            )
        return twins

    partition = _partition("CO", 2023, CO_2023)
    doubled = [*partition, *totals, *restated(2)]
    for ordering in (doubled, list(reversed(doubled))):
        with pytest.raises(fiscal_targets.ConflictingLatestFactsError):
            _compile(ordering)

    copied = [*partition, *totals, *restated(1)]
    for ordering in (copied, list(reversed(copied))):
        registry = _compile(ordering)
        bound = {
            spec.metadata["ledger_source_record_id"]: spec
            for spec in registry.specs
            if ".state_broad." in spec.name
        }
        # One total per measure binds, and feed order does not choose it.
        assert set(bound) == {fact["lineage"]["source_record_id"] for fact in totals}
        bands = _band_specs(registry)
        assert len(bands) == len(BINDING_BANDS) * len(MEASURES)
        for spec in bands.values():
            control = bound[spec.metadata["uprating_index_source_record_id"]]
            assert spec.metadata[PARENT_KEY] == control.name
            band, measure = spec.name.split(".")[-2:]
            assert spec.value / control.value == pytest.approx(
                _co_share(band, measure), rel=1e-12
            )


def test_an_excluded_state_total_anchors_no_bands(monkeypatch) -> None:
    """When a state's total is a reviewed support exclusion it does not bind,
    so the state's bands have no control and are dropped (and the release
    requirement for that state then fails)."""
    from microcosm.build.us_runtime import fiscal_targets

    excluded = (
        "irs_soi.ty2022.historic_table_2.state_broad.co.all.adjusted_gross_income"
    )
    monkeypatch.setitem(
        fiscal_targets.US_FISCAL_TARGET_SUPPORT_EXCLUSIONS, excluded, "test"
    )
    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )
    measures = {
        spec.metadata["source_measure_id"] for spec in _band_specs(registry).values()
    }

    assert excluded not in {spec.name for spec in registry.specs}
    assert measures == {"return_count"}


def test_the_exclusion_guard_sees_only_the_chosen_band_vintage(monkeypatch) -> None:
    """A reviewed TY2020 exclusion with a reviewed TY2023 bypass: the complete
    TY2021 bands are discarded by vintage choice before the guard runs, so
    they cannot trip it."""
    from microcosm.build.us_runtime import fiscal_targets

    cell = "historic_table_2.state_agi.co.1m_plus.return_count"
    monkeypatch.setitem(
        fiscal_targets.US_FISCAL_TARGET_SUPPORT_EXCLUSIONS,
        f"irs_soi.ty2020.{cell}",
        "test",
    )
    monkeypatch.setitem(
        fiscal_targets.US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES,
        f"irs_soi.ty2023.{cell}",
        "test",
    )
    registry = _compile(
        [
            *_partition("CO", 2021, CO_2023),
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )

    assert {
        spec.metadata["uprating_from_period"] for spec in _band_specs(registry).values()
    } == {"2023"}


def test_two_bound_state_totals_for_one_measure_are_refused() -> None:
    """A second state_broad record set for Colorado binds its own AGI total
    beside the first; the bands then have two candidate parents, and the
    compile refuses rather than choose one."""
    restated = "irs_soi.ty2022.historic_table_2.state_broad.co_restated"
    with pytest.raises(ValueError, match="Two all-returns rows bind for state 08"):
        _compile(
            [
                *_partition("CO", 2023, CO_2023),
                *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
                _state_total_fact(
                    "CO",
                    2022,
                    "adjusted_gross_income",
                    CO_2022_TOTAL_AGI,
                    record_set_id=restated,
                ),
            ]
        )


def test_only_a_state_level_all_returns_total_is_a_parent() -> None:
    """The parent filters, checked directly on the bound Colorado AGI total:
    the same spec stops being a parent when it is a filing-status slice, an
    AGI band, another return universe, a congressional district, or outside
    the Historic Table 2 record sets."""
    from microcosm.build.us_runtime import fiscal_targets
    from microcosm.calibrate import TargetRegistry

    registry = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )
    total = next(
        spec
        for spec in registry.specs
        if spec.name.endswith("state_broad.co.all.adjusted_gross_income")
    )

    parent = ("state", "historic_table_2", "adjusted_gross_income", "")

    def controls(**metadata):
        variant = replace(total, metadata={**total.metadata, **metadata})
        _rows, totals = fiscal_targets._soi_rows_and_totals(
            TargetRegistry([variant], country="us").specs
        )
        return {key: held for key, held in totals.items() if key == parent}

    assert set(controls()) == {parent}
    for decoy in (
        {"filing_status": "Single"},
        {"agi_lower_bound": "1000000.0"},
        {"agi_upper_bound": "1000000.0"},
        {"soi_return_universe": "returns_excluding_dependents"},
        {"congressional_district_geoid": "0801"},
        {"ledger_geography_level": "congressional_district"},
        {"ledger_layout_record_set_id": "irs_soi.ty2023.congressional_district_2022"},
    ):
        assert controls(**decoy) == {}, decoy


@pytest.mark.parametrize("bad_value", ["inf", float("inf"), "not-a-number"])
def test_a_partition_value_that_is_not_a_finite_number_is_refused(bad_value) -> None:
    """An infinite sub-floor value would make every share zero, and an
    unparseable one would silently count as zero; both refuse."""
    facts = [
        {**fact, "value": bad_value}
        if str(fact["lineage"]["source_record_id"]).endswith("under_1.return_count")
        else fact
        for fact in _partition("CO", 2023, CO_2023)
    ]
    with pytest.raises(ValueError, match="not a finite number"):
        _compile(
            [*facts, *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI)]
        )


def test_a_nan_bound_in_a_partition_is_refused() -> None:
    nan_under_1 = [
        {
            **fact,
            "universe_constraints": {
                "constraints": [{"variable": AGI, "operator": "<", "value": "nan"}]
            },
        }
        if str(fact["lineage"]["source_record_id"]).endswith("under_1.return_count")
        else fact
        for fact in _partition("CO", 2023, CO_2023)
    ]
    with pytest.raises(ValueError, match="NaN bound"):
        _compile(
            [
                *nan_under_1,
                *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
            ]
        )


def test_a_malformed_vintage_that_cannot_bind_does_not_stop_the_compile() -> None:
    """An overlapping TY2021 partition is never examined when the state's
    newest vintage (TY2023) is complete."""
    overlapping_2021 = [
        *_partition("CO", 2021, CO_2023),
        _band_fact("CO", 2021, "500k_plus", 500_000, None, "return_count", 1.0),
    ]
    registry = _compile(
        [
            *overlapping_2021,
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )

    assert {
        spec.metadata["uprating_from_period"] for spec in _band_specs(registry).values()
    } == {"2023"}


def test_period_contract_reads_the_period_a_rebased_band_sits_at() -> None:
    """Without aging, TY2023 AGI bands rebased onto a TY2022 state total hold
    2022-level dollars: at a 2023 build they violate the period contract like
    the state total they are shares of, and at a 2022 build neither does."""
    from microcosm.build.us_runtime.target_aging import (
        find_period_contract_violations,
    )
    from microcosm.calibrate import TargetRegistry

    compiled = _compile(
        [
            *_partition("CO", 2023, CO_2023),
            *_totals("CO", 2022, CO_2022_TOTAL_RETURNS, CO_2022_TOTAL_AGI),
        ]
    )
    # _compile waives the contract at its 2024 build; remove the waivers to
    # ask the contract afresh at other build periods.
    registry = TargetRegistry(
        [
            replace(
                spec,
                metadata={
                    key: value
                    for key, value in spec.metadata.items()
                    if key != "period_contract_waiver"
                },
            )
            for spec in compiled.specs
        ],
        country="us",
    )
    agi_bands = {
        name
        for name, spec in _band_specs(registry).items()
        if spec.metadata["source_measure_id"] == "adjusted_gross_income"
    }
    total = "irs_soi.ty2022.historic_table_2.state_broad.co.all.adjusted_gross_income"
    at_2023 = {
        violation.target_name
        for violation in find_period_contract_violations(registry, target_period=2023)
    }
    at_2022 = {
        violation.target_name
        for violation in find_period_contract_violations(registry, target_period=2022)
    }

    assert agi_bands | {total} <= at_2023
    assert not (agi_bands | {total}) & at_2022


# --------------------------------------------------------------------------
# Invariants over generated states (Hypothesis is a workspace dependency; the
# wheels job installs no test extras, so these skip there).


def _generated_state_facts(draw_values, postal: str, period: int):
    values = {}
    for band, lower, _ in BANDS:
        returns = draw_values(0, 10_000_000)
        mean = (lower or 0) + draw_values(0, 5_000_000)
        agi = -draw_values(0, 10**10) if band == "under_1" else returns * mean
        values[band] = (float(returns), float(agi))
    return values


def test_rebase_invariants_hold_for_generated_partitions() -> None:
    """For generated partitions and controls: every band equals control x
    band / partition; the binding bands of a state sum to control x their
    partition share; scaling a control scales exactly that state's bands;
    and the output never depends on feed order."""
    pytest.importorskip("hypothesis")
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    states = sorted(POSTAL_TO_FIPS)

    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        chosen=st.lists(st.sampled_from(states), min_size=1, max_size=3, unique=True),
        seed=st.integers(0, 2**32 - 1),
        scale=st.floats(0.25, 4.0, allow_nan=False, allow_infinity=False),
    )
    def check(chosen, seed, scale):
        rng = random.Random(seed)

        def draw(low, high):
            return rng.randint(low, high)

        facts = []
        expected = {}
        controls = {}
        for postal in chosen:
            values = _generated_state_facts(draw, postal, 2023)
            facts += _partition(postal, 2023, values)
            returns_total = float(draw(1, 10_000_000))
            agi_total = float(draw(1, 10**12))
            facts += _totals(postal, 2022, returns_total, agi_total)
            controls[postal] = (returns_total, agi_total)
            for column, measure in enumerate(MEASURES):
                partition = sum(value[column] for value in values.values())
                for band in BINDING_BANDS:
                    if partition == 0:
                        continue
                    expected[
                        f"irs_soi.ty2023.historic_table_2.state_agi."
                        f"{postal.lower()}.{band}.{measure}"
                    ] = controls[postal][column] * values[band][column] / partition

        bands = {
            name: spec.value for name, spec in _band_specs(_compile(facts)).items()
        }
        assert set(bands) == set(expected)
        for name, value in expected.items():
            assert bands[name] == pytest.approx(value, rel=1e-9, abs=1e-6)

        shuffled = list(facts)
        rng.shuffle(shuffled)
        reordered = {
            name: spec.value for name, spec in _band_specs(_compile(shuffled)).items()
        }
        assert reordered == pytest.approx(bands, rel=1e-12)

        first = chosen[0]
        scaled_facts = [
            {**fact, "value": fact["value"] * scale}
            if ".state_broad." in str(fact["lineage"]["source_record_id"])
            and f".{first.lower()}.all." in str(fact["lineage"]["source_record_id"])
            else fact
            for fact in facts
        ]
        scaled = {
            name: spec.value
            for name, spec in _band_specs(_compile(scaled_facts)).items()
        }
        for name, value in bands.items():
            factor = scale if f".state_agi.{first.lower()}." in name else 1.0
            assert scaled[name] == pytest.approx(value * factor, rel=1e-9, abs=1e-6)

    check()


# --------------------------------------------------------------------------
# The pinned Chronicle feed (skips where the feed is not on disk, as in CI)


def _load_repo_tool(name: str):
    path = paths_for("microcosm-build").repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_tool_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pinned_feed_registry():
    feed_path = _load_repo_tool("build_us_target_parity_manifest").DEFAULT_FEED_PATH
    if not feed_path.exists():
        pytest.skip(f"pinned feed not present at {feed_path}")
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    facts = load_ledger_consumer_artifact(
        feed_path,
        expected_facts_sha256=load_us_chronicle_feed().facts_sha256,
        expected_manifest_sha256=None,
    ).facts
    crosswalk = load_congressional_district_vintage_crosswalk(
        default_congressional_district_vintage_crosswalk_path()
    )
    registry = compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        congressional_district_vintage_crosswalk=crosswalk,
        age_targets=True,
    )
    return facts, registry


def test_pinned_feed_binds_every_state_band_from_ty2023(pinned_feed_registry) -> None:
    """51 states x 4 bands x 2 measures, all TY2023, each an exact share of
    its bound state total after aging; Colorado's $1M+ rows pinned.

    Since decision 2 of microcosm#1760 the state total that binds is the
    published Historic Table 2 total times one national factor: the Table 1.1
    national row over the Historic Table 2 US total. Since the move of the
    SOI state rows to tax year 2023 (microcosm#1760) the state total, the US
    total and the bands are all of TY2023. A band is a share of the state
    total."""
    facts, registry = pinned_feed_registry
    from microcosm.build.us_runtime import fiscal_targets

    bands = _band_specs(registry)
    published = fiscal_targets._soi_state_agi_band_rows(facts)
    totals = {
        (spec.metadata["state_fips"], spec.metadata["source_measure_id"]): spec
        for spec in registry.specs
        if spec.name.startswith("irs_soi.ty")
        and ".historic_table_2.state_broad." in spec.name
        and ".all." in spec.name
        and spec.metadata.get("source_measure_id") in MEASURES
    }

    assert len(bands) == 51 * len(BINDING_BANDS) * len(MEASURES)
    assert {spec.metadata["uprating_from_period"] for spec in bands.values()} == {
        "2023"
    }
    assert {name.split(".")[5] for name in bands} == set(BINDING_BANDS)
    for spec in bands.values():
        key = (spec.metadata["state_fips"], spec.metadata["source_measure_id"])
        parent = totals[key]
        # A band takes its parent's period keys: the parent's national control.
        assert spec.metadata[PARENT_KEY] == parent.name
        for name in ("uprating_index", "uprating_index_source_record_id"):
            assert spec.metadata[name] == parent.metadata[name]
        group = (*key, *fiscal_targets._state_agi_band_vintage(spec.metadata))
        tiling = fiscal_targets._state_agi_band_tiling(group, published[group])
        partition = math.fsum(value for _lower, _upper, value in tiling.values())
        assert spec.value / parent.value == pytest.approx(
            float(spec.metadata[VALUE_BEFORE_KEY]) / partition, rel=1e-12
        )

    top = bands[_co_name("1m_plus", "adjusted_gross_income")]
    share = 47_266_883_000 / sum(agi for _, agi in CO_2023.values())
    assert top.value / totals[("08", "adjusted_gross_income")].value == pytest.approx(
        share, rel=1e-12
    )
    national = {
        measure: float(totals[("08", measure)].metadata["uprating_factor"])
        for measure in MEASURES
    }
    assert national == {
        "return_count": pytest.approx(1.004083, abs=5e-7),
        "adjusted_gross_income": pytest.approx(1.003409, abs=5e-7),
    }
    assert top.value == pytest.approx(
        CO_2023_TOTAL_AGI
        * national["adjusted_gross_income"]
        * share
        * float(top.metadata["aging_factor"]),
        rel=1e-12,
    )
    top_returns = bands[_co_name("1m_plus", "return_count")]
    assert top_returns.value == pytest.approx(
        CO_2023_TOTAL_RETURNS
        * national["return_count"]
        * 15_610
        / sum(returns for returns, _ in CO_2023.values()),
        rel=1e-12,
    )


def test_pinned_feed_state_bands_have_means_inside_their_edges(
    pinned_feed_registry,
) -> None:
    """Every state band's aged AGI per return lies inside the band."""
    _, registry = pinned_feed_registry
    bands = _band_specs(registry)
    for name, spec in bands.items():
        if not name.endswith(".adjusted_gross_income"):
            continue
        returns = bands[name.removesuffix("adjusted_gross_income") + "return_count"]
        mean = spec.value / returns.value
        lower = float(spec.metadata["agi_lower_bound"])
        upper = float(spec.metadata["agi_upper_bound"])
        assert lower <= mean < upper, (name, mean)


def test_pinned_feed_state_top_tail_agrees_with_table_1_1(pinned_feed_registry) -> None:
    """Differential against the national owner of the AGI shape: summed over
    the states, the aged $500k-$1M and $1M+ bands come to 97%-100% of SOI
    Table 1.1's TY2023 classes aged to 2024 the same way. Table 1.1 also
    counts returns filed from other areas and Puerto Rico, which no state
    holds (1.2%-1.7% of these classes in the raw HT2 files), and the states'
    TY2022 totals grew like the nation's to TY2023 (AGI x1.0305 in HT2 and in
    Table 1.1; returns +0.19%), so the expected ratio is 0.98-0.99."""
    facts, registry = pinned_feed_registry
    bands = _band_specs(registry)
    table_1_1: dict[tuple[str, float, float], float] = {}
    for fact in facts:
        record_id = str(fact["lineage"]["source_record_id"])
        if not record_id.startswith("irs_soi.ty2023.table_1_1."):
            continue
        measure = record_id.rsplit(".", 1)[1]
        if measure not in MEASURES:
            continue
        if (fact.get("dimensions") or {}).get("filing_status", "all") != "all":
            continue
        lower, upper = -math.inf, math.inf
        for constraint in (fact.get("universe_constraints") or {}).get(
            "constraints"
        ) or []:
            if constraint["operator"] == ">=":
                lower = float(constraint["value"])
            elif constraint["operator"] == "<":
                upper = float(constraint["value"])
        if (lower, upper) != (-math.inf, math.inf):
            table_1_1[(measure, lower, upper)] = float(fact["value"])
    link = float(
        next(
            spec
            for spec in registry.specs
            if spec.name == "irs_soi.ty2023.table_1_1.all.adjusted_gross_income"
        ).metadata["aging_factor"]
    )

    for band, lower, upper in (
        ("500k_to_1m", 500_000.0, 1_000_000.0),
        ("1m_plus", 1_000_000.0, math.inf),
    ):
        for measure in MEASURES:
            national = sum(
                value
                for (class_measure, class_lower, class_upper), value in (
                    table_1_1.items()
                )
                if class_measure == measure
                and class_lower >= lower
                and class_upper <= upper
            )
            if measure == "adjusted_gross_income":
                national *= link
            states = sum(
                spec.value
                for name, spec in bands.items()
                if name.endswith(f".{band}.{measure}")
            )
            assert 0.97 <= states / national <= 1.0, (band, measure, states / national)


_CLASS_EDGES = (None, 0, 100, 200, 500, 1000, 1500, 2000, 5000, 10000, None)
_CLASS_MEANS = (-10, 50, 150, 300, 750, 1200, 1700, 3000, 7000, 12000)


def _national_table(year, *, wide=False, detailed=False):
    table = f"irs_soi.ty{year}.table_1_1"
    edges = tuple(x for x in _CLASS_EDGES if not wide or x != 200)
    means = (*_CLASS_MEANS[:2], 225, *_CLASS_MEANS[4:]) if wide else _CLASS_MEANS
    if detailed:
        edges = (None, 0.001, 5, 10, 15, 20, 25, 30, 40, 50, 75, *edges[2:])
        means = (-1, 3, 7, 12, 17, 22, 27, 35, 45, 60, 83, *means[2:])
    for lo, hi, mean in zip(edges[:-1], edges[1:], means, strict=True):
        for measure, value in zip(MEASURES, (1, mean * 1000), strict=True):
            band = f"{lo}_to_{hi}"
            constraints = [
                {"variable": AGI, "operator": op, "value": bound * 1000}
                for op, bound in ((">=", lo), ("<", hi))
                if bound is not None
            ]
            fact = _fact(
                source_record_id=f"{table}.{band}.{measure}",
                record_set_id=table,
                measure_id=measure,
                value=value,
                period=year,
                geography_level="country",
                geography_id="0100000US",
                dimensions={
                    "filing_status": "all",
                    "income_range": band,
                    **{
                        key: str(edge * 1000)
                        for key, edge in (("agi_lower_usd", lo), ("agi_upper_usd", hi))
                        if edge is not None
                    },
                },
                groupby_dimension=AGI,
                groupby_value_id=band,
                constraints=constraints,
            )
            fact["geography"]["name"] = "Test geography"
            yield _with_publisher_concept(fact)


def _national_registry(rows, *, parents=True, enabled=True):
    facts = [*_packaged_reference_facts(), *rows]
    if parents:
        # Ten returns with $26,140,000 in the classes, double both controls.
        facts.extend(
            _us_total_fact("irs_soi.ty2023.table_1_1", 2023, measure, value)
            for measure, value in zip(MEASURES, (20, 52_280_000), strict=True)
        )
    return compile_us_fiscal_target_registry(
        facts,
        target_period=2024,
        allow_unaged_dollar_targets=True,
        national_agi_class_targets=enabled,
    )


def _classes(registry):
    return {
        spec.name: spec.value
        for spec in registry.specs
        if spec.metadata.get("requires_national_agi_class_rebase") == "true"
    }


def test_national_agi_class_shares_and_aging():
    rows = list(_national_table(2022))
    assert (
        _national_registry(rows, enabled=False).specs
        == _national_registry([], enabled=False).specs
    )
    subtotal = _us_total_fact("irs_soi.ty2022.table_1_1", 2022, MEASURES[0], 8)
    subtotal["dimensions"]["income_range"] = "100k_plus"
    subtotal["layout"]["groupby_value_id"] = "100k_plus"
    subtotal["lineage"]["source_record_id"] = (
        "irs_soi.ty2022.table_1_1.100k_plus.return_count"
    )
    subtotal["universe_constraints"]["constraints"] = [
        {"variable": AGI, "operator": ">=", "value": 100000}
    ]
    registry = _national_registry([*rows, subtotal])
    values = _classes(registry)
    assert len(values) == 16
    aged = _classes(
        age_us_dollar_targets(
            registry,
            (_cbo_agi_fact(2023, 100), _cbo_agi_fact(2024, 105)),
            target_period=2024,
        )
    )
    for i in range(2, 10):
        lo, hi = _CLASS_EDGES[i : i + 2]
        prefix = f"irs_soi.ty2022.table_1_1.{lo}_to_{hi}."
        count, amount = (prefix + m for m in MEASURES)
        assert values[count] == aged[count] == 2.0000
        assert values[amount] == 2 * _CLASS_MEANS[i] * 1000
        assert aged[amount] == 2 * _CLASS_MEANS[i] * 1050
        assert lo * 1000 <= aged[amount] / aged[count] < (hi or math.inf) * 1000


def test_national_agi_class_one_complete_year():
    old = list(_national_table(2022, wide=True))
    new = list(_national_table(2023))
    assert _classes(_national_registry(old + new)) == _classes(_national_registry(new))
    # Only the amount has a gap. Both series must fall back together.
    fallback = _classes(
        _national_registry(old + new[:5] + new[6:] + list(_national_table(2025)))
    )
    assert len(fallback) == 14
    assert fallback == _classes(_national_registry(old))


def test_national_agi_class_overlap():
    with pytest.raises(ValueError, match="Overlapping national Table 1.1"):
        _national_registry(
            [*_national_table(2023), list(_national_table(2023, wide=True))[4]]
        )


def test_national_agi_class_requires_bound_parent(monkeypatch):
    from microcosm.build.us_runtime import fiscal_targets

    rows = list(_national_table(2023))
    assert not _classes(_national_registry(rows, parents=False))
    for measure in MEASURES:
        monkeypatch.setitem(
            fiscal_targets.US_FISCAL_TARGET_SUPPORT_EXCLUSIONS,
            f"irs_soi.ty2023.table_1_1.all.{measure}",
            "test",
        )
    assert not _classes(_national_registry(rows))


def test_national_aliases_pass_build_guard():
    from test_support.microcosm_build.us_fiscal_refresh_builder import (
        load_builder_module,
    )

    registry = _national_registry(list(_national_table(2023)))
    assert len(_classes(registry)) == 16
    load_builder_module()._assert_supported_ledger_filter_metadata(registry.specs)


@pytest.mark.parametrize("edge", ["agi_lower_usd", "agi_upper_usd"])
def test_national_aliases_must_agree(edge):
    rows = list(_national_table(2023))
    rows[4]["dimensions"][edge] = "123"
    with pytest.raises(ValueError, match=f"conflicting {edge}"):
        _national_registry(rows)


def _mixed_registry(enabled):
    facts = list(_national_table(2023, detailed=True))
    # One return per class. The first eleven sum to 310 thousand,
    # the other eight to 26,100 thousand. Each state has one such set.
    cells = [
        (1, -1),
        (2, 10),
        (3, 51),
        (3, 107),
        (1, 60),
        (1, 83),
        (1, 150),
        (1, 300),
        (1, 750),
        (5, 24900),
    ]
    values = {
        band: (count, amount * 1000)
        for (band, _, _), (count, amount) in zip(BANDS, cells, strict=True)
    }
    for postal in POSTAL_TO_FIPS:
        facts.extend(_partition(postal, 2023, values))
        facts.extend(
            map(_with_publisher_concept, _totals(postal, 2023, 19, 26_410_000))
        )
    # Both US totals include one more set outside the states.
    for table in ("historic_table_2.us", "table_1_1"):
        for measure, total in zip(MEASURES, (19, 26_410_000), strict=True):
            facts.append(
                _us_total_fact(f"irs_soi.ty2023.{table}", 2023, measure, total * 52)
            )
    crosswalk = []
    table = "irs_soi.ty2023.congressional_district_2023.agi_classes"
    for district in ("0601", "0602"):
        source = f"5001800US{district}"
        crosswalk.append(
            {
                "source_geography_id": source,
                "target_geography_id": f"5001900US{district}",
                "weight": 1.0,
            }
        )
        for lo, hi in ((100000, 200000), (200000, 500000), (500000, None)):
            for measure in MEASURES:
                fact = _fact(
                    source_record_id=f"{table}.{district}.{lo}.{measure}",
                    record_set_id=table,
                    measure_id=measure,
                    value=1,
                    period=2023,
                    geography_level="congressional_district",
                    geography_id=source,
                    dimensions={"filing_status": "all"},
                    groupby_dimension=AGI,
                    groupby_value_id=str(lo),
                    constraints=[
                        {"variable": AGI, "operator": op, "value": bound}
                        for op, bound in ((">=", lo), ("<", hi))
                        if bound is not None
                    ],
                )
                facts.append(_with_publisher_concept(fact))
    for fact in facts:
        fact["domain"] = "all_individual_income_tax_returns"
    return compile_us_fiscal_target_registry(
        [*_packaged_reference_facts(), *facts],
        congressional_district_vintage_crosswalk=crosswalk,
        allow_unaged_dollar_targets=True,
        national_agi_class_targets=enabled,
    )


def test_mixed_agi_classes_preserve_shared_rows():
    off = _mixed_registry(False)
    assert len(_band_specs(off)) == 51 * 4 * 2
    assert sum("congressional_district_geoid" in s.metadata for s in off.specs) == 12
    on = _mixed_registry(True)
    classes = _classes(on)
    assert len(classes) == 16
    assert list(off.specs) == [s for s in on.specs if s.name not in classes]


def test_mixed_agi_release_surface():
    from test_support.microcosm_build.us_fiscal_refresh_builder import (
        load_builder_module,
    )

    builder = load_builder_module()
    off, on = _mixed_registry(False), _mixed_registry(True)
    builder._assert_supported_ledger_filter_metadata(on.specs)

    def parity(registry):
        return builder.us_release_target_parity_gate(
            builder._without_opt_in_target_families(registry)
        )

    # The invented feed omits unrelated families on both runs.
    assert parity(off) == parity(on)
    rules = builder.national_agi_class_requirements()
    assert len(rules) == 16
    total = next(
        rule
        for rule in US_FISCAL_TARGET_COVERAGE_REQUIREMENTS
        if rule.requirement_id == "irs_agi_distribution"
    )
    assert target_profile_coverage_gate(on.specs, (total, *rules)).passed
    assert not target_profile_coverage_gate(off.specs, rules).passed
    # Each numerator is one class, divided by 19 returns or $26,410,000,
    # then multiplied by a national control 52 times the denominator.
    expected = {}
    for i, mean in enumerate((150, 300, 750, 1200, 1700, 3000, 7000, 12000), 2):
        lo, hi = _CLASS_EDGES[i : i + 2]
        prefix = f"irs_soi.ty2023.table_1_1.{lo}_to_{hi}."
        expected[prefix + "return_count"] = 52.0000
        expected[prefix + "adjusted_gross_income"] = 52.0000 * mean * 1000
    for mode in ("full", "national_state"):
        specs, _ = builder._select_target_surface(on.specs, mode)
        assert {s.name: s.value for s in specs if s.name in expected} == expected


@pytest.mark.parametrize("fault", ["overlap", "unreadable"])
def test_national_vintage_ignores_older_errors(fault):
    old = list(_national_table(2022))
    if fault == "overlap":
        old.append(list(_national_table(2022, wide=True))[4])
    else:
        old[5]["value"] = "broken"
    new = list(_national_table(2023))
    assert _classes(_national_registry(old + new)) == _classes(_national_registry(new))


@pytest.mark.parametrize("form", [dict, SimpleNamespace])
def test_national_vintage_suppression_moves_both_measures(form):
    old = list(_national_table(2022))
    new = list(_national_table(2023))
    new[5]["value"] = None
    new[5] = form(**new[5])
    assert _classes(_national_registry(old + new)) == _classes(_national_registry(old))


@pytest.mark.parametrize("form", [dict, SimpleNamespace])
@pytest.mark.parametrize("value", ["broken", "missing"])
def test_national_vintage_names_table_for_invalid_amount(value, form):
    rows = list(_national_table(2023))
    rows[4]["value"] = value
    if value == "missing":
        del rows[4]["value"]
    rows[4] = form(**rows[4])
    with pytest.raises(ValueError, match="National Table 1.1 AGI band"):
        _national_registry([*_national_table(2022), *rows])


def test_separate_agi_partition_receipts():
    from microcosm.build.us_runtime.cross_grain_declarations import NATIONAL_AGI_CLASSES
    from microcosm.build.us_runtime.target_nesting import (
        last_pass_receipt,
        nesting_record,
    )

    with nesting_record() as receipts:
        _mixed_registry(True)
    for partition in (STATE_AGI_BANDS, NATIONAL_AGI_CLASSES):
        receipt = last_pass_receipt(receipts, partition)
        assert [block["partition"] for block in receipt["partitions"]] == [partition]

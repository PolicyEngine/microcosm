"""US congressional-district geography-vintage translation tests."""

import json

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.ledger_cells import LedgerRowConflictError
from microcosm.build.us_runtime import (
    SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID,
    compile_us_fiscal_target_registry,
    congressional_district_distribution_from_ledger_facts,
    load_congressional_district_vintage_crosswalk,
    target_nesting,
    translate_congressional_district_facts_to_current_vintage,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    congressional_district_vintage_sources,
)
from microcosm.build.us_runtime.cross_grain_declarations import DISTRICT_SOI
from microcosm.build.us_runtime.fiscal_targets import US_FISCAL_TARGET_REFERENCES
from test_support.microcosm_build.us_fiscal_targets import soi_record_set_spec_id


def test_translate_cd_facts_conserves_values_and_records_lineage() -> None:
    facts = [
        _soi_cd_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        _soi_cd_fact(
            "adjusted_gross_income",
            60.0,
            geography_id="5001700US0653",
            source_row_id="ca_53",
        ),
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 3.0,
        },
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0602",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US0653",
            "target_geography_id": "5001900US0602",
            "weight": 2.0,
        },
    ]

    translated = translate_congressional_district_facts_to_current_vintage(
        facts,
        crosswalk,
        crosswalk_basis="block_population",
    )

    by_geography = {fact["geography"]["id"]: fact for fact in translated}
    assert set(by_geography) == {"5001900US0601", "5001900US0602"}
    assert by_geography["5001900US0601"]["value"] == pytest.approx(75.0)
    assert by_geography["5001900US0602"]["value"] == pytest.approx(85.0)
    # The Census Bureau's district names, which the ACS local release's
    # population targets for the same ids also carry (microcosm#1335).
    assert by_geography["5001900US0601"]["geography"]["name"] == (
        "Congressional District 1 (119th Congress), California"
    )
    assert by_geography["5001900US0602"]["layout"]["groupby_value_label"] == (
        "Congressional District 2 (119th Congress), California"
    )
    merged_lineage = by_geography["5001900US0602"]["lineage"]
    assert merged_lineage["target_geography_vintage"] == "119th_congress"
    assert (
        merged_lineage["congressional_district_vintage_crosswalk_basis"]
        == "block_population"
    )
    # The source ids keep the record set of the pinned district file, which is
    # stamped with its own tax year, 2022, since Chronicle 13294b93.
    assert merged_lineage["source_record_ids"] == [
        f"{SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID}.ca_01.adjusted_gross_income",
        f"{SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID}.ca_53.adjusted_gross_income",
    ]
    assert by_geography["5001900US0602"]["lineage"]["source_record_id"].startswith(
        f"{SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID}.current_cd.0602."
    )


_COPY_SOURCES = ("5001700US0601", "5001700US0602", "5001700US0653")
_COPY_TARGETS = ("5001900US0601", "5001900US0602", "5001900US0603")
#: The copies of a source row: for each, whether it leaves ``income_range`` out.
_copies = st.lists(st.booleans(), max_size=2)


@settings(max_examples=100, deadline=None)
@given(
    values=st.fixed_dictionaries(
        {}, optional=dict.fromkeys(_COPY_SOURCES, st.integers(1, 1_000))
    ).filter(bool),
    weights=st.fixed_dictionaries(
        {
            source: st.lists(st.integers(0, 3), min_size=3, max_size=3).filter(any)
            for source in _COPY_SOURCES
        }
    ),
    copies=st.fixed_dictionaries(dict.fromkeys(_COPY_SOURCES, _copies)),
    first_row_bare=st.booleans(),
    data=st.data(),
)
# A copy of one source district that leaves income_range out, and a split
# crosswalk (the seventh review of microcosm#1791).
@example(
    values={"5001700US0601": 2, "5001700US0602": 3},
    weights=dict.fromkeys(_COPY_SOURCES, [1, 1, 0]),
    copies={"5001700US0601": [True], "5001700US0602": [], "5001700US0653": []},
    first_row_bare=False,
    data=None,
)
def test_translation_counts_a_source_district_one_time(
    values, weights, copies, first_row_bare, data
) -> None:
    """Property: up to three source districts with one row each, a crosswalk
    that splits and merges them, and copies of any row under other fact ids,
    each with ``income_range=all`` or without it, at any place in the feed.
    The translation gives each current district the value that it gives
    without the copies, the values add to the sum of the source rows, each
    translated fact names each of its source districts one time and every
    fact that gives one of them, and feed order changes nothing. A second row
    of a source district with another value refuses the translation."""

    crosswalk = [
        {
            "source_geography_id": source,
            "target_geography_id": target,
            "weight": float(weight),
        }
        for source in _COPY_SOURCES
        for target, weight in zip(_COPY_TARGETS, weights[source], strict=True)
        if weight
    ]

    def row(source: str, name: str, *, bare: bool, value: float | None = None):
        fact = _soi_cd_fact(
            "adjusted_gross_income",
            float(values[source] if value is None else value),
            geography_id=source,
            source_row_id=f"{source[-4:]}{name}",
        )
        if bare:
            del fact["dimensions"]["income_range"]
        return fact

    alone = [row(source, "", bare=first_row_bare) for source in values]
    twins = [
        row(source, f".copy{number}", bare=bare)
        for source in values
        for number, bare in enumerate(copies[source])
    ]
    feed = [*alone, *twins]
    if data is not None:
        feed = data.draw(st.permutations(feed))

    def by_district(facts):
        translated = translate_congressional_district_facts_to_current_vintage(
            facts, crosswalk
        )
        districts = {fact["geography"]["id"]: fact for fact in translated}
        assert len(districts) == len(translated)
        return districts

    expected = by_district(alone)
    found = by_district(feed)
    assert found.keys() == expected.keys()
    for district, fact in found.items():
        assert fact["value"] == pytest.approx(expected[district]["value"])
        sources = congressional_district_vintage_sources(fact)
        assert sorted(sources) == sorted(
            source
            for source in values
            if weights[source][_COPY_TARGETS.index(district)]
        )
        assert set(fact["lineage"]["source_record_ids"]) == {
            given["lineage"]["source_record_id"]
            for given in feed
            if given["geography"]["id"] in sources
        }
    assert sum(fact["value"] for fact in found.values()) == pytest.approx(
        sum(values.values())
    )
    reversed_feed = by_district(feed[::-1])
    assert {
        district: (fact["source_record_id"], fact["value"])
        for district, fact in reversed_feed.items()
    } == {
        district: (fact["source_record_id"], pytest.approx(fact["value"]))
        for district, fact in found.items()
    }

    source = next(iter(values))
    other_value = row(
        source, ".other", bare=not first_row_bare, value=values[source] + 1
    )
    with pytest.raises(
        LedgerRowConflictError, match="congressional district crosswalk"
    ):
        translate_congressional_district_facts_to_current_vintage(
            [*feed, other_value], crosswalk
        )


def test_translate_cd_facts_requires_crosswalk_for_old_vintage_rows() -> None:
    facts = [
        _soi_cd_fact(
            "return_count",
            100.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        )
    ]

    with pytest.raises(ValueError, match="missing source geography"):
        translate_congressional_district_facts_to_current_vintage(
            facts,
            [
                {
                    "source_geography_id": "5001700US0602",
                    "target_geography_id": "5001900US0602",
                    "weight": 1.0,
                }
            ],
        )


def test_translate_cd_facts_rejects_cross_state_crosswalk_rows() -> None:
    facts = [
        _soi_cd_fact(
            "return_count",
            100.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        )
    ]

    with pytest.raises(ValueError, match="must stay within the source state"):
        translate_congressional_district_facts_to_current_vintage(
            facts,
            [
                {
                    "source_geography_id": "5001700US0601",
                    "target_geography_id": "5001900US0801",
                    "weight": 1.0,
                }
            ],
        )


def test_translate_cd_facts_rejects_invalid_source_values() -> None:
    fact = _soi_cd_fact(
        "return_count",
        100.0,
        geography_id="5001700US0601",
        source_row_id="ca_01",
    )
    fact["value"] = "not-a-number"

    with pytest.raises(ValueError, match="has invalid value"):
        translate_congressional_district_facts_to_current_vintage(
            [fact],
            [
                {
                    "source_geography_id": "5001700US0601",
                    "target_geography_id": "5001900US0601",
                    "weight": 1.0,
                }
            ],
        )


def test_load_cd_vintage_crosswalk_from_csv_normalizes_weights(tmp_path) -> None:
    path = tmp_path / "cd_crosswalk.csv"
    path.write_text(
        "source_geography_id,target_geography_id,weight\n"
        "5001700US0807,5001900US0807,2\n"
        "5001700US0807,5001900US0808,1\n"
    )

    crosswalk = load_congressional_district_vintage_crosswalk(path)

    assert crosswalk["share"].tolist() == pytest.approx([2.0 / 3.0, 1.0 / 3.0])


def test_compile_us_fiscal_targets_can_use_translated_current_cd_surface() -> None:
    # The district file's own state row is the parent of its district rows,
    # and it equals their sum, so the nesting keeps the translated values.
    facts = [
        *_packaged_reference_facts(),
        _soi_cd_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        _soi_cd_fact(
            "adjusted_gross_income",
            60.0,
            geography_id="5001700US0653",
            source_row_id="ca_53",
        ),
        _soi_cd_fact(
            "adjusted_gross_income",
            160.0,
            geography_id="0400000US06",
            source_row_id="ca_total",
            geography_level="state",
        ),
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 3.0,
        },
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0602",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US0653",
            "target_geography_id": "5001900US0602",
            "weight": 2.0,
        },
    ]

    registry = compile_us_fiscal_target_registry(
        facts,
        congressional_district_vintage_crosswalk=crosswalk,
        allow_unaged_dollar_targets=True,
    )

    cd_specs = {
        spec.metadata["congressional_district_geoid"]: spec
        for spec in registry.specs
        if spec.metadata.get("source_measure_id") == "adjusted_gross_income"
        and spec.metadata.get("ledger_geography_level") == "congressional_district"
    }
    assert set(cd_specs) == {"0601", "0602"}
    assert cd_specs["0601"].metadata["ledger_geography_id"] == "5001900US0601"
    assert cd_specs["0601"].metadata["ledger_geography_vintage"] == "119th_congress"
    assert "hierarchy_reconciliation_factor" not in cd_specs["0601"].metadata
    assert cd_specs["0601"].value == pytest.approx(75.0)
    assert cd_specs["0602"].value == pytest.approx(85.0)


def test__given_missing_statewide_source_cd__then_matching_state_fact_is_split_to_current_cds() -> (
    None
):
    # Given
    facts = [
        _soi_cd_fact(
            "adjusted_gross_income",
            10.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        _soi_state_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="0400000US30",
            source_row_id="mt_total",
        ),
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3001",
            "weight": 2.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3002",
            "weight": 3.0,
        },
    ]

    # When
    translated = translate_congressional_district_facts_to_current_vintage(
        facts,
        crosswalk,
        crosswalk_basis="block_population",
    )

    # Then
    by_geography = {
        fact["geography"]["id"]: fact
        for fact in translated
        if fact["geography"]["level"] == "congressional_district"
        and str(fact["geography"]["id"]).startswith("5001900US30")
    }
    assert set(by_geography) == {"5001900US3001", "5001900US3002"}
    assert by_geography["5001900US3001"]["value"] == pytest.approx(40.0)
    assert by_geography["5001900US3002"]["value"] == pytest.approx(60.0)
    assert (
        by_geography["5001900US3001"]["lineage"][
            "congressional_district_state_total_proxy_source_geography_id"
        ]
        == "0400000US30"
    )
    assert (
        by_geography["5001900US3001"]["lineage"][
            "congressional_district_vintage_source_geography_id"
        ]
        == "5001700US3000"
    )
    assert by_geography["5001900US3001"]["lineage"][
        "congressional_district_vintage_contributions"
    ][0]["source_record_id"].startswith(
        "irs_soi.ty2023.state_agi.mt_total.adjusted_gross_income"
        ".state_total_proxy_cd.5001700US3000."
    )


def test__given_existing_source_cd_state__then_state_total_proxy_is_not_added() -> None:
    # Given
    facts = [
        _soi_state_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="0400000US30",
            source_row_id="mt_total",
        ),
        _soi_cd_fact(
            "adjusted_gross_income",
            10.0,
            geography_id="5001700US3000",
            source_row_id="mt_00",
        ),
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3001",
            "weight": 2.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3002",
            "weight": 3.0,
        },
    ]

    # When
    translated = translate_congressional_district_facts_to_current_vintage(
        facts,
        crosswalk,
    )

    # Then
    by_geography = {
        fact["geography"]["id"]: fact
        for fact in translated
        if fact["geography"]["level"] == "congressional_district"
    }
    assert set(by_geography) == {"5001900US3001", "5001900US3002"}
    assert by_geography["5001900US3001"]["value"] == pytest.approx(4.0)
    assert by_geography["5001900US3002"]["value"] == pytest.approx(6.0)


def test__given_non_soi_source_cd_fact__then_soi_state_total_proxy_still_applies() -> (
    None
):
    # Given
    facts = [
        _non_soi_cd_fact(
            "population",
            500.0,
            geography_id="5001700US3000",
            source_row_id="mt_00",
        ),
        _soi_cd_fact(
            "adjusted_gross_income",
            10.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        _soi_state_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="0400000US30",
            source_row_id="mt_total",
        ),
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3001",
            "weight": 2.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3002",
            "weight": 3.0,
        },
    ]

    # When
    translated = translate_congressional_district_facts_to_current_vintage(
        facts,
        crosswalk,
    )

    # Then
    soi_mt_facts = {
        fact["geography"]["id"]: fact
        for fact in translated
        if fact["geography"]["level"] == "congressional_district"
        and str(fact["geography"]["id"]).startswith("5001900US30")
        and fact["source"]["source_name"] == "irs_soi"
    }
    assert set(soi_mt_facts) == {"5001900US3001", "5001900US3002"}
    assert soi_mt_facts["5001900US3001"]["value"] == pytest.approx(40.0)
    assert soi_mt_facts["5001900US3002"]["value"] == pytest.approx(60.0)


def test__given_state_fact_shape_absent_from_source_cds__then_proxy_is_not_added() -> (
    None
):
    # Given
    unmatched_state_fact = _soi_state_fact(
        "adjusted_gross_income",
        100.0,
        geography_id="0400000US30",
        source_row_id="mt_total",
    )
    unmatched_state_fact["dimensions"] = {
        "income_range": "state_only_range",
        "filing_status": "all",
    }
    facts = [
        _soi_cd_fact(
            "adjusted_gross_income",
            10.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        unmatched_state_fact,
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3001",
            "weight": 1.0,
        },
    ]

    # When
    translated = translate_congressional_district_facts_to_current_vintage(
        facts,
        crosswalk,
    )

    # Then
    by_geography = {
        fact["geography"]["id"]: fact
        for fact in translated
        if fact["geography"]["level"] == "congressional_district"
    }
    assert set(by_geography) == {"5001900US0601"}


def test__given_state_fact_universe_differs_from_source_cds__then_proxy_is_not_added() -> (
    None
):
    # Given
    itemized_state_fact = _soi_state_fact(
        "adjusted_gross_income",
        100.0,
        geography_id="0400000US30",
        source_row_id="mt_total",
    )
    itemized_state_fact["layout"]["record_set_id"] = (
        "irs_soi.ty2023.itemized_all_returns.mt"
    )
    facts = [
        _soi_cd_fact(
            "adjusted_gross_income",
            10.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        itemized_state_fact,
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3001",
            "weight": 1.0,
        },
    ]

    # When
    translated = translate_congressional_district_facts_to_current_vintage(
        facts,
        crosswalk,
    )

    # Then
    by_geography = {
        fact["geography"]["id"]: fact
        for fact in translated
        if fact["geography"]["level"] == "congressional_district"
    }
    assert set(by_geography) == {"5001900US0601"}


def test__given_state_proxy_cd_targets__then_the_compile_keeps_them_off() -> None:
    """The translation fills the current seats of a state with one seat on the
    source plan (Montana on the 117th plan) from its state total. Each filled
    seat is a population share of the state row, not a district figure, so
    the compile keeps them off and the state row binds the state
    (``target_nesting``: ``at_large_on_source_plan``)."""

    # Given
    facts = [
        *_packaged_reference_facts(),
        _soi_cd_fact(
            "adjusted_gross_income",
            10.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        _soi_state_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="0400000US30",
            source_row_id="mt_total",
        ),
    ]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3001",
            "weight": 2.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3002",
            "weight": 3.0,
        },
    ]

    # When
    translated = translate_congressional_district_facts_to_current_vintage(
        facts, crosswalk, crosswalk_basis="block_population"
    )
    receipts = target_nesting.start_nesting_receipts()
    try:
        registry = compile_us_fiscal_target_registry(
            facts,
            congressional_district_vintage_crosswalk=crosswalk,
            allow_unaged_dollar_targets=True,
        )
    finally:
        target_nesting.stop_nesting_receipts()

    # Then
    filled = {
        str(fact["geography"]["id"]): fact["value"]
        for fact in translated
        if str(fact["geography"]["id"]).startswith("5001900US30")
    }
    assert filled == {
        "5001900US3001": pytest.approx(40.0),
        "5001900US3002": pytest.approx(60.0),
    }
    assert not [
        spec
        for spec in registry.specs
        if spec.metadata.get("ledger_geography_level") == "congressional_district"
        and str(spec.metadata.get("ledger_geography_id")).startswith("5001900US30")
    ]
    district = target_nesting.last_pass_receipt(receipts, DISTRICT_SOI)
    # California has one seat in this crosswalk too.
    assert district["at_large_on_source_plan"] == ["06", "30"]
    assert district["dropped"] == {"at_large_on_source_plan": 3}


def test_cd_distribution_accepts_translated_current_cd_facts() -> None:
    translated = translate_congressional_district_facts_to_current_vintage(
        [
            _soi_cd_fact(
                "return_count",
                100.0,
                geography_id="5001700US0807",
                source_row_id="co_07",
            )
        ],
        [
            {
                "source_geography_id": "5001700US0807",
                "target_geography_id": "5001900US0807",
                "weight": 2.0,
            },
            {
                "source_geography_id": "5001700US0807",
                "target_geography_id": "5001900US0808",
                "weight": 1.0,
            },
        ],
    )

    distribution = congressional_district_distribution_from_ledger_facts(translated)

    assert distribution["congressional_district_geoid"].tolist() == ["0807", "0808"]
    assert distribution["sampling_weight"].tolist() == pytest.approx(
        [200.0 / 3.0, 100.0 / 3.0]
    )


def _soi_cd_fact(
    measure_id: str,
    value: float,
    *,
    geography_id: str,
    source_row_id: str,
    geography_level: str = "congressional_district",
) -> dict[str, object]:
    source_record_id = (
        f"{SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID}.{source_row_id}.{measure_id}"
    )
    return {
        "label": f"Test label for {source_record_id}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{source_row_id}.{measure_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{source_row_id}.{measure_id}",
        "legacy_fact_key": f"ledger.fact.v1:{source_row_id}.{measure_id}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": geography_level,
            "id": geography_id,
            "name": f"Test geography {geography_id}",
            "vintage": "117th_congress",
        },
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "dimensions": {"income_range": "all", "filing_status": "all"},
        "dimension_labels": {
            "filing_status": "Filing status",
            "income_range": "Income range",
            "irs_soi.congressional_district": "Congressional district",
        },
        "dimension_value_labels": {
            "filing_status": {"all": "All filing statuses"},
            "income_range": {"all": "All income ranges"},
            "irs_soi.congressional_district": {
                source_row_id: f"Test district {source_row_id}"
            },
        },
        "layout": {
            "record_set_id": SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID,
            "record_set_spec_id": soi_record_set_spec_id(
                SOI_CONGRESSIONAL_DISTRICT_RECORD_SET_ID
            ),
            "groupby_dimension": "irs_soi.congressional_district",
            "groupby_dimension_label": "Congressional district",
            "groupby_value_id": source_row_id,
            "groupby_value_label": f"Test district {source_row_id}",
            "measure_id": measure_id,
            "source_row_id": source_row_id,
        },
        "observed_measure": {
            "source_name": "irs_soi",
            "source_table": "SOI congressional district returns",
            "source_measure_id": measure_id,
            "source_concept": measure_id,
            "unit": "usd",
        },
        "source": {
            "source_name": "irs_soi",
            "source_table": "SOI congressional district returns",
            "source_sha256": "sha",
            "vintage": "tax_year_2023",
            "url": "https://example.org/soi-cd",
        },
    }


def _non_soi_cd_fact(
    measure_id: str,
    value: float,
    *,
    geography_id: str,
    source_row_id: str,
) -> dict[str, object]:
    fact = _soi_cd_fact(
        measure_id,
        value,
        geography_id=geography_id,
        source_row_id=source_row_id,
    )
    source_record_id = f"census_acs.congressional_district.{source_row_id}.{measure_id}"
    fact["lineage"] = {"source_record_id": source_record_id}
    fact["layout"]["record_set_id"] = "census_acs.congressional_district"
    del fact["layout"]["record_set_spec_id"]
    fact["observed_measure"]["source_name"] = "census_acs"
    fact["observed_measure"]["source_table"] = "ACS congressional district"
    fact["observed_measure"]["source_measure_id"] = measure_id
    fact["source"]["source_name"] = "census_acs"
    fact["source"]["source_table"] = "ACS congressional district"
    return fact


def _soi_state_fact(
    measure_id: str,
    value: float,
    *,
    geography_id: str,
    source_row_id: str,
) -> dict[str, object]:
    source_record_id = f"irs_soi.ty2023.state_agi.{source_row_id}.{measure_id}"
    return {
        "label": f"Test label for {source_record_id}",
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{source_row_id}.{measure_id}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{source_row_id}.{measure_id}",
        "legacy_fact_key": f"ledger.fact.v1:{source_row_id}.{measure_id}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": "state",
            "id": geography_id,
            "name": f"Test geography {geography_id}",
            "vintage": "state_fips",
        },
        "entity": {"name": "tax_unit"},
        "aggregation": {"method": "sum"},
        "dimensions": {"income_range": "all", "filing_status": "all"},
        "dimension_labels": {
            "filing_status": "Filing status",
            "income_range": "Income range",
            "irs_soi.state": "State",
        },
        "dimension_value_labels": {
            "filing_status": {"all": "All filing statuses"},
            "income_range": {"all": "All income ranges"},
            "irs_soi.state": {source_row_id: f"Test state {source_row_id}"},
        },
        "layout": {
            "record_set_id": "irs_soi.ty2023.state_agi",
            "groupby_dimension": "irs_soi.state",
            "groupby_dimension_label": "State",
            "groupby_value_id": source_row_id,
            "groupby_value_label": f"Test state {source_row_id}",
            "measure_id": measure_id,
            "source_row_id": source_row_id,
        },
        "observed_measure": {
            "source_name": "irs_soi",
            "source_table": "SOI state AGI",
            "source_measure_id": measure_id,
            "source_concept": measure_id,
            "unit": "usd",
        },
        "source": {
            "source_name": "irs_soi",
            "source_table": "SOI state AGI",
            "source_sha256": "sha",
            "vintage": "tax_year_2023",
            "url": "https://example.org/soi-state",
        },
    }


def _packaged_reference_facts() -> list[dict[str, object]]:
    return [
        _ledger_fact_for_reference(reference, value=index + 1)
        for index, reference in enumerate(US_FISCAL_TARGET_REFERENCES)
    ]


def _ledger_fact_for_reference(reference, *, value: float) -> dict[str, object]:
    source_record_id = reference.ledger_source_record_id or reference.name
    return {
        "label": f"Test label for {source_record_id}",
        "lineage": {"source_record_id": source_record_id},
        "value": value,
        "period": {
            "type": reference.ledger_selector["period_type"],
            "value": reference.period,
        },
        "entity": {"name": reference.entity},
        "aggregation": {"method": "sum"},
        "geography": {
            "level": "country",
            "id": "0100000US",
            "name": "United States",
        },
        "dimensions": {},
        "layout": {
            "record_set_id": f"{reference.family}.record_set",
            "groupby_dimension": "",
            "groupby_value_id": "all",
            "measure_id": reference.measure or reference.name,
        },
        "observed_measure": {
            "source_name": reference.family,
            "source_table": f"{reference.family} table",
            "source_measure_id": reference.measure or reference.name,
            "source_concept": reference.measure or reference.name,
            "unit": "usd",
        },
        "source": {
            "source_name": reference.family,
            "source_table": f"{reference.family} table",
            "vintage": str(reference.period),
            "url": "https://example.org/reference",
        },
    }


def _re_epoch_to_chronicle(fact: dict[str, object]) -> dict[str, object]:
    """The same source fact as Chronicle emits it after the rename cutover.

    Identical canonical payload; ``ledger.<family>.v2`` domains replaced by
    their ``chronicle.<family>.v3`` siblings (PolicyEngine/chronicle#143).
    """
    chronicle = dict(fact)
    for field, domain in (
        ("aggregate_fact_key", "chronicle.aggregate_fact.v3"),
        ("semantic_fact_key", "chronicle.semantic_fact.v3"),
    ):
        value = chronicle.get(field)
        if isinstance(value, str):
            chronicle[field] = f"{domain}:{value.split(':', 1)[1]}"
    chronicle.pop("legacy_fact_key", None)
    return chronicle


def test__given_chronicle_era_source_rows__then_derived_cd_keys_are_unchanged() -> None:
    """The Chronicle rename must not re-identify Microcosm-derived facts.

    Translated and proxy facts are minted into Microcosm's own
    ``microcosm.derived_fact.*`` / ``microcosm.semantic_fact.*`` namespaces,
    which sit outside both Chronicle eras and are frozen at v1
    (microcosm#639). Their digests are computed from the source row's
    *semantic* identity, never from its key, so a feed that crosses the
    cutover must mint byte-identical derived keys — otherwise every target
    pinned to one would silently stop resolving on cutover day.
    """
    ledger_era_facts = [
        _soi_cd_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        _soi_cd_fact(
            "adjusted_gross_income",
            60.0,
            geography_id="5001700US0653",
            source_row_id="ca_53",
        ),
    ]
    chronicle_era_facts = [_re_epoch_to_chronicle(fact) for fact in ledger_era_facts]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US0653",
            "target_geography_id": "5001900US0602",
            "weight": 1.0,
        },
    ]

    def _translate(facts):
        return translate_congressional_district_facts_to_current_vintage(
            facts, crosswalk, crosswalk_basis="block_population"
        )

    from_ledger = _translate(ledger_era_facts)
    from_chronicle = _translate(chronicle_era_facts)

    def _keys(translated):
        return sorted(
            (
                fact["geography"]["id"],
                fact["aggregate_fact_key"],
                fact["semantic_fact_key"],
            )
            for fact in translated
        )

    assert _keys(from_chronicle) == _keys(from_ledger)
    for fact in from_chronicle:
        assert fact["aggregate_fact_key"].startswith(
            "microcosm.derived_fact.congressional_district_vintage.v1:"
        )
        assert fact["semantic_fact_key"].startswith(
            "microcosm.semantic_fact.congressional_district_vintage.v1:"
        )
        # The derived row carries neither epoch: it is Microcosm's fact now.
        assert "legacy_fact_key" not in fact


def test__given_chronicle_era_state_rows__then_proxy_cd_keys_are_unchanged() -> None:
    """The state-total-proxy mint is epoch-independent for the same reason.

    Its digest covers the source record id, the proxy district, and the
    value — never the source row's Chronicle key — so a chronicle-era state
    fact produces the same proxy identity a ledger-era one does.
    """
    ledger_era_facts = [
        _soi_cd_fact(
            "adjusted_gross_income",
            10.0,
            geography_id="5001700US0601",
            source_row_id="ca_01",
        ),
        _soi_state_fact(
            "adjusted_gross_income",
            100.0,
            geography_id="0400000US30",
            source_row_id="mt_total",
        ),
    ]
    chronicle_era_facts = [_re_epoch_to_chronicle(fact) for fact in ledger_era_facts]
    crosswalk = [
        {
            "source_geography_id": "5001700US0601",
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3001",
            "weight": 2.0,
        },
        {
            "source_geography_id": "5001700US3000",
            "target_geography_id": "5001900US3002",
            "weight": 3.0,
        },
    ]

    def _translate(facts):
        return translate_congressional_district_facts_to_current_vintage(
            facts, crosswalk, crosswalk_basis="block_population"
        )

    def _derived_identity(translated):
        # Passthrough rows keep their own Chronicle keys verbatim — that is the
        # opaque-carriage rule. Only the Microcosm-minted rows are compared.
        return sorted(
            (
                fact["geography"]["id"],
                fact["aggregate_fact_key"],
                fact["semantic_fact_key"],
                json.dumps(fact["lineage"], sort_keys=True),
            )
            for fact in translated
            if str(fact.get("aggregate_fact_key", "")).startswith("microcosm.")
        )

    from_chronicle = _derived_identity(_translate(chronicle_era_facts))

    assert from_chronicle == _derived_identity(_translate(ledger_era_facts))
    # The proxy digest reaches the compared identity through the lineage: the
    # proxy fact is minted, then translated, so its source_record_id (digest
    # included) is what the derived row records.
    assert any(
        "congressional_district_state_total_proxy_source_record_id" in lineage
        for _, _, _, lineage in from_chronicle
    )


def test_translation_refuses_mixed_period_types_before_summing():
    facts = [
        _soi_cd_fact(
            "adjusted_gross_income",
            100.0,
            geography_id=f"5001700US060{i}",
            source_row_id=f"ca_0{i}",
        )
        for i in (1, 2)
    ]
    facts[1]["period"]["type"] = "calendar_year"
    crosswalk = [
        {
            "source_geography_id": fact["geography"]["id"],
            "target_geography_id": "5001900US0601",
            "weight": 1.0,
        }
        for fact in facts
    ]
    with pytest.raises(ValueError, match="Mixed period types.*tax_year.*calendar_year"):
        translate_congressional_district_facts_to_current_vintage(facts, crosswalk)

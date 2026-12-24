"""Scotland's property income by income band (microcosm#1999).

Every tape record below is made up for the test; nothing here reads the
licensed SPI tape. The committed resource, the contract's band rows and their
cross-grain relations are regenerated together by
``tools/build_uk_scottish_property_band_shares.py``.
"""

from __future__ import annotations

import copy
import functools
import json
import math
from collections.abc import Iterator
from importlib import resources
from typing import Any

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.uk_runtime.cross_grain_declarations import (
    UK_CROSS_GRAIN_DECLARATIONS_RESOURCE,
    uk_cross_grain_coverage_violations,
)
from microcosm.build.uk_runtime.scottish_property_bands import (
    BAND_TARGET_MEASURES,
    SCOTTISH_PROPERTY_TOTAL_TARGETS,
    ScottishPropertyBandShares,
    contract_with_scottish_property_bands,
    declarations_with_scottish_property_band_relations,
    load_uk_scottish_property_band_shares,
    render_contract,
    render_declarations,
    scottish_property_band_payload,
    scottish_property_band_relations,
    scottish_property_band_target_ids,
    tabulate_scottish_property_bands,
)

_CONTRACT = "uk_population_targets.json"
_EDGES = (12_570, 50_000, 150_000)
_BAND_ROW = "hmrc.spi_scotland_property.taxpayers_20000_to_30000"


def _contract_text() -> str:
    return (
        resources.files("microcosm.build.uk")
        .joinpath(_CONTRACT)
        .read_text(encoding="utf-8")
    )


def _declarations_text() -> str:
    return (
        resources.files("microcosm.build.uk")
        .joinpath(UK_CROSS_GRAIN_DECLARATIONS_RESOURCE)
        .read_text(encoding="utf-8")
    )


@functools.lru_cache(maxsize=1)
def _committed_targets() -> dict[str, dict[str, Any]]:
    contract = json.loads(_contract_text())
    return {target["target_id"]: target for target in contract["targets"]}


def _band_filters(band, *, key: str, name: str) -> list[dict[str, Any]]:
    filters = []
    if band.lower is not None:
        filters.append({key: name, "operator": ">=", "value": band.lower})
    if band.upper is not None:
        filters.append({key: name, "operator": "<", "value": band.upper})
    return filters


def _keys(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def test_committed_contract_holds_the_band_rows_the_resource_renders() -> None:
    text = _contract_text()
    shares = load_uk_scottish_property_band_shares()
    rendered = contract_with_scottish_property_bands(json.loads(text), shares)
    assert render_contract(rendered) == text
    # Rendering drops the rows it finds first, so it is idempotent.
    assert contract_with_scottish_property_bands(rendered, shares) == rendered


def test_committed_resource_holds_shares_of_merged_bands_only() -> None:
    shares = load_uk_scottish_property_band_shares()
    payload = shares.payload
    assert shares.calibration_year == 2025
    assert len(shares.bands) >= 2
    edges = set(payload["parameters"]["table_3_7_lower_edges"])
    for band in shares.bands:
        assert band.lower is None or band.lower in edges
        assert band.upper is None or band.upper in edges
    # Disclosure control: no record count or effective size of the licensed
    # tape is committed, only shares of bands that pass the merge rule.
    named = {key.lower() for key in _keys(payload)}
    assert not {key for key in named if "record" in key or "effective_size_" in key}
    tampered = copy.deepcopy(payload)
    tampered["bands"][0][2] += 1e-6
    with pytest.raises(ValueError, match="add to one|stale"):
        ScottishPropertyBandShares.from_payload(tampered)


def test_band_rows_split_their_total_row_exactly() -> None:
    contract = json.loads(_contract_text())
    shares = load_uk_scottish_property_band_shares()
    by_id = {target["target_id"]: target for target in contract["targets"]}
    ids = scottish_property_band_target_ids(shares.bands)
    assert len(set(ids)) == 2 * len(shares.bands)
    metric_names = [by_id[i]["bindings"]["policyengine"]["metric_name"] for i in ids]
    assert len(set(metric_names)) == len(ids)
    for measure in BAND_TARGET_MEASURES:
        total = by_id[SCOTTISH_PROPERTY_TOTAL_TARGETS[measure]]
        rows = [by_id[i] for i in ids if i.startswith(f"{total['target_id']}_")]
        assert len(rows) == len(shares.bands)
        assert math.fsum(row["value_operands"][0]["weight"] for row in rows) == (
            pytest.approx(total["value_operands"][0]["weight"], rel=1e-12)
        )
        for row, band in zip(rows, shares.bands, strict=True):
            assert row["value_operands"][0]["weight"] == pytest.approx(
                total["value_operands"][0]["weight"] * band.share(measure), rel=1e-15
            )
            for key in (
                "family",
                "geography_levels",
                "value_operation",
                "ledger_selector",
                "category_id",
                "uprating_index",
            ):
                assert row[key] == total[key], (row["target_id"], key)
            operand, own = (
                {k: v for k, v in o.items() if k not in {"weight", "label"}}
                for o in (row["value_operands"][0], total["value_operands"][0])
            )
            assert operand == own
            assert row["measurement"]["filters"] == [
                *total["measurement"]["filters"],
                *_band_filters(band, key="concept", name="uk.income.total.amount"),
            ]
            policyengine = row["bindings"]["policyengine"]
            assert policyengine["filters"] == [
                *total["bindings"]["policyengine"]["filters"],
                *_band_filters(
                    band, key="variable", name="total_income_after_loss_relief_annual"
                ),
            ]


def test_band_rows_sit_after_their_totals_in_registry_parity() -> None:
    contract = json.loads(_contract_text())
    shares = load_uk_scottish_property_band_shares()
    ids = list(scottish_property_band_target_ids(shares.bands))
    totals = list(SCOTTISH_PROPERTY_TOTAL_TARGETS.values())
    parity = contract["registry_parity"]
    for sequence in (
        [target["target_id"] for target in contract["targets"]],
        parity["scope_target_ids"],
        list(parity["unmapped_declarations"]),
    ):
        at = sequence.index(totals[-1]) + 1
        assert sequence[at : at + len(ids)] == ids
    assert all(parity["unmapped_declarations"][i] for i in ids)


def test_committed_declarations_hold_the_band_rows_relations() -> None:
    contract = json.loads(_contract_text())
    text = _declarations_text()
    rendered = declarations_with_scottish_property_band_relations(
        json.loads(text), contract
    )
    assert render_declarations(rendered) == text
    # Deriving drops the relations it finds first, so it is idempotent.
    assert (
        declarations_with_scottish_property_band_relations(rendered, contract)
        == rendered
    )


def test_band_rows_sit_inside_the_regional_rows_of_their_band() -> None:
    # Fixed example, the committed case: six of the eight bands share both
    # edges with a band of SPI Table 3.11's regional rows. The lowest band
    # (under £20,000) and the top (£150,000 and over) share one edge only.
    relations = scottish_property_band_relations(
        _committed_targets(), json.loads(_declarations_text())
    )
    edges = (
        (20_000, 30_000),
        (30_000, 40_000),
        (40_000, 50_000),
        (50_000, 70_000),
        (70_000, 100_000),
        (100_000, 150_000),
    )
    assert [(relation["part"], relation["whole"]) for relation in relations] == [
        (
            f"hmrc.spi_scotland_property.taxpayers_{lower}_to_{upper}",
            f"hmrc.spi_region.taxpayers_by_region_{lower}_{upper}",
        )
        for lower, upper in edges
    ]


@given(
    partners=st.lists(
        st.tuples(
            st.sets(st.integers(min_value=0, max_value=4)),
            st.booleans(),
            st.booleans(),
        ),
        min_size=1,
        max_size=4,
    )
)
@settings(max_examples=100, deadline=None)
def test_relations_declare_each_overlap_a_band_row_narrows(partners) -> None:
    # Made-up rows beside one committed band row. Each keeps some of the
    # band row's filters, may add one of its own, and sits at the band row's
    # grain or another. A row the band row narrows gets one subset relation
    # (the band row the part); a row that narrows the band row refuses;
    # equal or incomparable filters and the same grain are no overlap.
    band = _committed_targets()[_BAND_ROW]
    filters = band["measurement"]["filters"]
    assert len(filters) == 5
    targets = {_BAND_ROW: band}
    expected, refused = [], False
    for index, (kept, adds, same_grain) in enumerate(partners):
        partner = copy.deepcopy(band)
        partner["target_id"] = f"test.partner_{index}"
        partner["geography_levels"] = (
            ["country"] if same_grain else ["country", "region"]
        )
        own = [{"concept": f"test.own_{index}", "operator": ">", "value": 0}]
        partner["measurement"]["filters"] = [
            *(clause for i, clause in enumerate(filters) if i in kept),
            *(own if adds else []),
        ]
        targets[partner["target_id"]] = partner
        if same_grain:
            continue
        if not adds and len(kept) < len(filters):
            expected.append((_BAND_ROW, partner["target_id"]))
        elif adds and len(kept) == len(filters):
            refused = True
    declarations = json.loads(_declarations_text())
    if refused:
        with pytest.raises(ValueError, match="without narrowing"):
            scottish_property_band_relations(targets, declarations)
        return
    relations = scottish_property_band_relations(targets, declarations)
    assert [(relation["part"], relation["whole"]) for relation in relations] == (
        expected
    )
    for relation in relations:
        assert relation["targets"] == sorted((relation["part"], relation["whole"]))
        whole = targets[relation["whole"]]["measurement"]["filters"]
        for clause in filters:
            if clause not in whole:
                assert clause["concept"] in relation["reason"]
    declared = {**declarations, "relations": [*declarations["relations"], *relations]}
    gaps = [
        violation
        for violation in uk_cross_grain_coverage_violations(targets, declared)
        if violation["kind"] == "undeclared_overlap"
        and _BAND_ROW in violation["target_id"].split(",")
    ]
    assert gaps == []


def _record(fact, ti, incprop, *, scottish=1, taxpayer=1) -> dict[str, float]:
    return {
        "FACT": fact,
        "TAXPAYER": taxpayer,
        "SCOT_TXP": scottish,
        "TI": ti,
        "INCPROP": incprop,
    }


def _fixed_tape() -> pd.DataFrame:
    rows = [
        # Lowest band, one record below the personal allowance.
        *(_record(10, ti, 10) for ti in (10_000, 20_000, 30_000)),
        _record(70, 20_000, 10, scottish=0),
        *(_record(10, 60_000, 20) for _ in range(3)),
        _record(70, 60_000, 20, scottish=0),
        # The tape's top band counts twice the published landlords.
        *(_record(10, 200_000, 40) for _ in range(3)),
        _record(70, 200_000, 40, scottish=0),
        # Outside the universe: a non-taxpayer, no property income, a loss.
        _record(500, 20_000, 10, taxpayer=2),
        _record(500, 60_000, 0),
        _record(500, 200_000, -5),
    ]
    return pd.DataFrame(rows)


_PUBLISHED = {
    "count": {12_570: 100.0, 50_000: 100.0, 150_000: 50.0},
    "amount": {12_570: 1_000.0, 50_000: 2_000.0, 150_000: 4_000.0},
}


def test_tabulation_fixed_example() -> None:
    growth = {"count": dict.fromkeys(_EDGES, 1.0), "amount": dict.fromkeys(_EDGES, 1.0)}
    growth["count"][150_000] = 2.0
    bands, audit = tabulate_scottish_property_bands(
        _fixed_tape(), _PUBLISHED, growth, minimum_effective_size=1.0
    )
    assert [(band.lower, band.upper) for band in bands] == [
        (None, 50_000),
        (50_000, 150_000),
        (150_000, None),
    ]
    # Counts 30, 30 and 30 halved by the top band's factor; amounts 300,
    # 600 and 1,200.
    assert [band.count_share_base for band in bands] == pytest.approx([0.4, 0.4, 0.2])
    assert [band.amount_share_base for band in bands] == pytest.approx(
        [1 / 7, 2 / 7, 4 / 7]
    )
    assert [band.count_share_target for band in bands] == pytest.approx([1 / 3] * 3)
    assert [band.amount_share_target for band in bands] == pytest.approx(
        [1 / 7, 2 / 7, 4 / 7]
    )
    assert audit["post_stratification_factors"]["count"]["150000"] == pytest.approx(0.5)
    assert [run["records"] for run in audit["runs"]] == [3, 3, 3]

    # The two lower bands merge when the lowest is too thin on its own.
    tape = pd.concat(
        [_fixed_tape(), pd.DataFrame([_record(10, 200_000, 40) for _ in range(2)])]
    )
    bands, _ = tabulate_scottish_property_bands(
        tape, _PUBLISHED, growth, minimum_effective_size=4.0
    )
    assert [(band.lower, band.upper) for band in bands] == [
        (None, 150_000),
        (150_000, None),
    ]


def test_tabulation_refusals() -> None:
    growth = {measure: dict.fromkeys(_EDGES, 1.0) for measure in BAND_TARGET_MEASURES}
    thin = _fixed_tape()
    thin = thin.drop(thin.index[(thin["TI"] == 200_000) & (thin["SCOT_TXP"] == 1)][:1])
    with pytest.raises(ValueError, match="disclosure floor"):
        tabulate_scottish_property_bands(
            thin, _PUBLISHED, growth, minimum_effective_size=1.0
        )
    # All three bands together reach 6.5 (count 8.3, amount 7.0); no two do.
    with pytest.raises(ValueError, match="one band only"):
        tabulate_scottish_property_bands(
            _fixed_tape(), _PUBLISHED, growth, minimum_effective_size=6.5
        )
    with pytest.raises(ValueError, match="lacks the columns"):
        tabulate_scottish_property_bands(
            _fixed_tape().drop(columns="SCOT_TXP"), _PUBLISHED, growth
        )


def _assert_same_bands(found, expected) -> None:
    assert [(band.lower, band.upper) for band in found] == [
        (band.lower, band.upper) for band in expected
    ]
    for a, b in zip(found, expected, strict=True):
        for measure in BAND_TARGET_MEASURES:
            for target in (False, True):
                assert a.share(measure, target=target) == pytest.approx(
                    b.share(measure, target=target), rel=1e-9
                )


_EXTRA = st.lists(
    st.tuples(
        st.floats(min_value=1.0, max_value=500.0),
        st.floats(min_value=0.0, max_value=400_000.0),
        st.floats(min_value=-50.0, max_value=5_000.0),
        st.sampled_from([0, 1]),
        st.sampled_from([1, 2]),
    ),
    max_size=40,
)


@given(
    _EXTRA,
    st.floats(min_value=0.01, max_value=100.0),
    st.lists(st.floats(min_value=0.8, max_value=1.3), min_size=6, max_size=6),
)
@settings(max_examples=100, deadline=None)
def test_tabulation_rules_hold_for_any_tape(
    extra, scale: float, factors: list[float]
) -> None:
    tape = pd.concat(
        [
            _fixed_tape(),
            pd.DataFrame(
                [_record(f, ti, p, scottish=s, taxpayer=t) for f, ti, p, s, t in extra],
                columns=["FACT", "TAXPAYER", "SCOT_TXP", "TI", "INCPROP"],
            ),
        ],
        ignore_index=True,
    )
    growth = {
        "count": dict(zip(_EDGES, factors[:3], strict=True)),
        "amount": dict(zip(_EDGES, factors[3:], strict=True)),
    }
    bands, _ = tabulate_scottish_property_bands(
        tape, _PUBLISHED, growth, minimum_effective_size=1.0
    )
    for measure in BAND_TARGET_MEASURES:
        for target in (False, True):
            values = [band.share(measure, target=target) for band in bands]
            assert all(0 < value <= 1 for value in values)
            assert math.fsum(values) == pytest.approx(1.0, abs=1e-12)

    # The split is the published UK cells' split of Scotland, so a common
    # weight scale moves nothing.
    scaled = tape.assign(FACT=tape["FACT"] * scale)
    _assert_same_bands(
        tabulate_scottish_property_bands(
            scaled, _PUBLISHED, growth, minimum_effective_size=1.0
        )[0],
        bands,
    )
    # Records outside the universe change nothing.
    outside = pd.concat(
        [
            tape,
            pd.DataFrame(
                [_record(1e4, 60_000, 1e4, taxpayer=2), _record(1e4, 60_000, 0)]
            ),
        ],
        ignore_index=True,
    )
    assert (
        tabulate_scottish_property_bands(
            outside, _PUBLISHED, growth, minimum_effective_size=1.0
        )[0]
        == bands
    )


def test_payload_round_trips_through_validation() -> None:
    growth = {measure: dict.fromkeys(_EDGES, 1.0) for measure in BAND_TARGET_MEASURES}
    bands, _ = tabulate_scottish_property_bands(
        _fixed_tape(), _PUBLISHED, growth, minimum_effective_size=1.0
    )
    payload = scottish_property_band_payload(
        bands,
        inputs={"spi_tape": {"filename": "synthetic"}},
        parameters={"calibration_year": 2025, "table_3_7_lower_edges": list(_EDGES)},
        built_on="2026-12-15",
    )
    loaded = ScottishPropertyBandShares.from_payload(json.loads(json.dumps(payload)))
    assert loaded.bands == bands
    assert loaded.calibration_year == 2025

"""The shared index finds a selector's facts as a scan of every fact does (3.2 · 3).

``LedgerFactIndex.matching`` looks only among the facts whose values equal a
selector's in its pinned fields, and ``selected_fact_filter`` tells the loader
which rows any selector matches. Both must give what
``_fact_matches_selector`` gives over every fact, in file order. The last tests
check that for every selector of the committed UK, Belgian and New Zealand
reference documents, on rows that each differ from a row the selector selects
in one field.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from typing import Any

import pytest

from microcosm.build import ledger_targets
from microcosm.build.country_spec import load_country_spec
from microcosm.build.ledger_targets import (
    LedgerTargetReference,
    _fact_matches_selector,
    compile_ledger_target_references,
    reference_fact_selectors,
)
from microcosm.build.reference_profiles import REFERENCE_DOCUMENT_KEYS
from microcosm.build.transport.target_kernels import parse_reference_document
from test_support.paths import paths_for

_BUILD = paths_for("microcosm-build").package / "src/microcosm/build"


def _fact(
    source: str = "ons",
    concept: str = "ons.a",
    *,
    geography: str = "K02000001",
    level: str = "country",
    period: object = 2025,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "source": {"source_name": source},
        "observed_measure": {"source_concept": concept},
        "geography": {"id": geography, "level": level},
        "period": {"type": "calendar_year", "value": period},
        "value": 1.0,
        **extra,
    }


def _scan(facts: Sequence[object], selector: Mapping[str, object]) -> list[int]:
    """The positions of every fact the selector matches, by a scan of them all."""

    return [
        position
        for position, fact in enumerate(facts)
        if _fact_matches_selector(fact, selector)
    ]


def _positions(facts: Sequence[object], found: Sequence[object]) -> list[int]:
    """The positions of ``found`` in ``facts``, by identity, in the order found.

    Two equal facts at two positions are two facts, as a scan counts them.
    """

    remaining: dict[int, list[int]] = {}
    for position, fact in enumerate(facts):
        remaining.setdefault(id(fact), []).append(position)
    return [remaining[id(fact)].pop(0) for fact in found]


_FACTS = (
    _fact("ons", "ons.a"),
    _fact("hmrc", "hmrc.a", source_record_id="hmrc-1"),
    _fact("ons", "ons.b", geography="E12000007", level="region"),
    _fact("lps", "lps.a", period="2024"),
    _fact("hmrc", "hmrc.a", geography="E12000007", level="region"),
    {
        "observed_measure": {
            "source_name": "dwp",
            "source_concept": "dwp.a",
            "source_table": "table-2",
        },
        "geography": {"id": "K02000001", "level": "country"},
        "period": {"type": "fiscal_year", "value": "2024-25"},
        "filters": {"age_band": "65+"},
        "layout": {"measure_id": "m-1", "record_set_id": "rs-1"},
        "assertion": "source_projection",
    },
    _fact("ons", "ons.a", filters={"sex": "female"}),
    {
        **_fact("ons", "ons.a"),
        "source": {"source_name": "ons", "source_table": "table-1"},
    },
)


@pytest.mark.parametrize(
    "selector",
    [
        {},
        {"source_name": "ons"},
        {"source_name": ["hmrc", "lps"]},
        {"source_name": ("lps", "ons")},
        {"source_name": "absent"},
        {"source_name": "dwp"},
        {"source_concept": "hmrc.a"},
        {"source_name": "ons", "source_concept": "ons.a"},
        {"source_name": "ons", "geography_id": ["E12000007", "K02000001"]},
        {"period_value": 2025},
        {"period_value": "2024"},
        {"period_value": ["2024", 2025]},
        {"source_table": "table-1"},
        {"source_table": "table-2"},
        {"source_measure_id": "m-1"},
        {"record_set_id": "rs-1"},
        {"layout_record_set_id": "rs-1"},
        {"assertion": "observation"},
        {"assertion": "source_projection"},
        {"source_record_id": "hmrc-1"},
        {"source_name": None, "geography_id": ""},
        {"dimensions": []},
        {"source_name": "ons", "dimensions": []},
        {"dimensions": ["sex"]},
        {"dimensions": {"sex": "female"}},
        {"dimension_values": {"age_band": "65+"}},
        {"source_name": "ons", "dimension_values": {"sex": ["male", "female"]}},
        {"source_measure_id_by_opening_year": {"2024": "m-1"}},
    ],
)
def test_matching_gives_what_a_scan_gives_in_file_order(selector):
    index = ledger_targets.LedgerFactIndex.build(_FACTS)

    assert _positions(_FACTS, index.matching(selector)) == _scan(_FACTS, selector)


def test_matching_counts_one_fact_at_two_positions_twice():
    repeated = _FACTS[0]
    facts = (repeated, _FACTS[1], repeated)
    index = ledger_targets.LedgerFactIndex.build(facts)

    found = index.matching({"source_name": "ons"})

    assert len(found) == 2
    assert all(fact is repeated for fact in found)


def test_matching_reads_the_index_without_rescanning_every_fact(monkeypatch):
    """A pinned selector is confirmed only on the facts its group holds."""

    index = ledger_targets.LedgerFactIndex.build(_FACTS)
    index.matching({"source_name": "hmrc"})  # build the group first
    confirmed = []
    original = ledger_targets._fact_matches_selector

    def counting(fact, selector):
        confirmed.append(fact)
        return original(fact, selector)

    monkeypatch.setattr(ledger_targets, "_fact_matches_selector", counting)

    found = index.matching({"source_name": "hmrc"})

    assert [fact["source"]["source_name"] for fact in found] == ["hmrc", "hmrc"]
    assert len(confirmed) == 2


@pytest.mark.parametrize(
    ("selector", "message"),
    [
        ({"aggregation_method": "sum"}, "Unsupported Ledger fact selector field"),
        ({"source_name": "absent", "source_measure_id": []}, "empty list"),
        ({"source_name": "absent", "geography_id": ()}, "empty list"),
        ({"source_name": "absent", "dimension_values": {"band": []}}, "empty pin"),
        ({"source_name": "absent", "dimension_values": "band"}, "must be a mapping"),
        ({"source_name": "absent", "dimensions": "band"}, "mapping or list"),
        (
            {"source_name": "absent", "source_measure_id_by_opening_year": {}},
            "non-empty mapping",
        ),
    ],
)
def test_matching_refuses_a_malformed_selector_before_reading_a_fact(selector, message):
    """A selector the scan would refuse is refused even where no fact matches."""

    for facts in ((), _FACTS):
        with pytest.raises(ValueError, match=message):
            ledger_targets.LedgerFactIndex.build(facts).matching(selector)


def test_matching_any_gives_each_fact_once_in_file_order():
    index = ledger_targets.LedgerFactIndex.build(_FACTS)
    selectors = (
        {"source_name": "lps"},
        {"source_concept": "ons.a"},
        {"source_name": "ons", "geography_id": "K02000001"},
    )

    found = index.matching_any(selectors)

    expected = [
        position
        for position, fact in enumerate(_FACTS)
        if any(_fact_matches_selector(fact, selector) for selector in selectors)
    ]
    assert _positions(_FACTS, found) == expected


def test_matching_any_of_no_selectors_is_every_fact():
    index = ledger_targets.LedgerFactIndex.build(_FACTS)

    assert index.matching_any(()) == _FACTS


@pytest.mark.parametrize(
    "selector",
    [
        {},
        {"source_name": "ons"},
        {"source_name": ["hmrc", "lps"]},
        {"source_name": "ons", "geography_id": "E12000007"},
    ],
)
def test_an_index_made_by_its_constructor_matches_as_a_scan_matches(selector):
    # Review round 1, low: the constructor left the positions empty, so
    # ``matching({})`` returned nothing and a pinned selector raised.
    index = ledger_targets.LedgerFactIndex(
        facts=_FACTS, by_identifier={}, by_aggregate_fact_key={}
    )

    assert _positions(_FACTS, index.matching(selector)) == _scan(_FACTS, selector)
    assert _positions(_FACTS, index.matching_any([selector])) == _scan(_FACTS, selector)


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("source_name", "ons", [0, 2, 6, 7]),
        ("source_name", "dwp", [5]),
        ("source_name", "absent", []),
        ("geography_id", "E12000007", [2, 4]),
        ("period_value", 2025, [0, 1, 2, 4, 6, 7]),
        ("source_table", "table-2", [5]),
    ],
)
def test_with_field_gives_the_facts_with_that_value_in_file_order(
    field, value, expected
):
    index = ledger_targets.LedgerFactIndex.build(_FACTS)

    assert _positions(_FACTS, index.with_field(field, value)) == expected


@pytest.mark.parametrize("field", ["dimensions", "dimension_values", "bogus"])
def test_with_field_refuses_a_field_it_cannot_group_by(field):
    with pytest.raises(ValueError):
        ledger_targets.LedgerFactIndex.build(_FACTS).with_field(field, "x")


def test_build_keeps_the_lookups_by_identifier_and_aggregate_key():
    first = _fact(aggregate_fact_key="agg-1", semantic_fact_key="sem-1")
    second = _fact(aggregate_fact_key="agg-1", lineage={"source_record_id": "rec-2"})
    index = ledger_targets.LedgerFactIndex.build([first, second, first])

    assert index.lookup("agg-1") == (first, second)
    assert index.lookup("sem-1") == (first,)
    assert index.lookup("rec-2") == (second,)
    assert index.lookup("absent") == ()
    assert index.by_aggregate_fact_key["agg-1"] == (first, second, first)
    assert index.facts == (first, second, first)


def test_the_compiler_uses_an_index_built_beforehand_as_it_is():
    facts = tuple(
        {
            **_fact("hmrc", "hmrc.a", geography=geography, level=level),
            "aggregate_fact_key": f"ledger.aggregate_fact.v2:{geography}",
            "aggregation": {"method": "sum"},
            "entity": {"name": "household"},
            "value": value,
        }
        for geography, level, value in (
            ("K02000001", "country", 10.0),
            ("E12000007", "region", 4.0),
        )
    )
    reference = LedgerTargetReference(
        name="t",
        ledger_selector={"source_name": "hmrc", "geography_id": "K02000001"},
        entity="household",
        measure="m",
        period=2025,
    )
    index = ledger_targets.LedgerFactIndex.build(facts)

    from_index = compile_ledger_target_references(index, [reference], country="uk")
    from_rows = compile_ledger_target_references(facts, [reference], country="uk")

    assert [spec.value for spec in from_index.specs] == [10.0]

    assert from_index.specs == from_rows.specs
    assert from_index.version == from_rows.version


@pytest.mark.parametrize(
    "selectors",
    [
        [],
        [{"source_name": "ons"}],
        [{"source_name": ["hmrc", "lps"]}, {"source_concept": "dwp.a"}],
        [{"dimensions": []}],
        [{"source_name": "ons", "dimensions": ["sex"]}, {"period_value": "2024"}],
        [{"source_table": "table-1"}, {"source_name": "ons", "source_table": "x"}],
    ],
)
def test_selected_fact_filter_keeps_what_any_selector_matches(selectors):
    keep_fact = ledger_targets.selected_fact_filter(selectors)

    assert [keep_fact(fact) for fact in _FACTS] == [
        any(_fact_matches_selector(fact, selector) for selector in selectors)
        for fact in _FACTS
    ]


def test_selected_fact_filter_of_no_selectors_keeps_nothing():
    keep_fact = ledger_targets.selected_fact_filter(())

    assert not any(keep_fact(fact) for fact in _FACTS)


@pytest.mark.parametrize(
    ("selector", "message"),
    [
        ({"aggregation_method": "sum"}, "Unsupported Ledger fact selector field"),
        ({"source_measure_id": []}, "empty list"),
        ({"dimension_values": {"band": []}}, "empty pin"),
    ],
)
def test_selected_fact_filter_refuses_a_malformed_selector_when_built(
    selector, message
):
    with pytest.raises(ValueError, match=message):
        ledger_targets.selected_fact_filter([{"source_name": "ons"}, selector])


# Every selector of the committed reference documents. Each selector gets a row
# built to match it, and rows that each differ from that row in one field.
# Selectors are taken a few at a time, so that one index holds the rows of
# several selectors and their groups share keys, while the scan the index is
# compared with stays small enough to run on every pull request.

_SELECTORS_PER_FILE = 4

#: Where a row holds each field the index groups by, and where else
#: ``_selector_candidates`` reads it from.
_FIELD_PATHS: Mapping[str, tuple[tuple[str, ...], ...]] = {
    "aggregate_fact_key": (("aggregate_fact_key",),),
    "semantic_fact_key": (("semantic_fact_key",),),
    "legacy_fact_key": (("legacy_fact_key",),),
    "source_record_id": (("source_record_id",), ("lineage", "source_record_id")),
    "source_name": (("source", "source_name"), ("observed_measure", "source_name")),
    "source_table": (
        ("source", "source_table"),
        ("observed_measure", "source_table"),
    ),
    "source_measure_id": (
        ("observed_measure", "source_measure_id"),
        ("layout", "measure_id"),
    ),
    "source_concept": (
        ("observed_measure", "source_concept"),
        ("measure", "concept"),
    ),
    "period_type": (("period", "type"),),
    "period_value": (("period", "value"),),
    "geography_level": (("geography", "level"),),
    "geography_id": (("geography", "id"),),
    "geography_vintage": (("geography", "vintage"),),
    "entity_name": (("entity", "name"),),
    "record_set_id": (("layout", "record_set_id"),),
    "layout_record_set_id": (("layout", "record_set_id"),),
    "record_set_spec_id": (("layout", "record_set_spec_id"),),
    "layout_record_set_spec_id": (("layout", "record_set_spec_id"),),
    "groupby_dimension": (("layout", "groupby_dimension"),),
    "layout_groupby_dimension": (("layout", "groupby_dimension"),),
    "layout_groupby_value_id": (("layout", "groupby_value_id"),),
    "layout_measure_id": (("layout", "measure_id"),),
    "domain": (("domain",), ("universe_constraints", "domain")),
    "assertion": (("assertion",),),
}


def _put(row: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    current = row
    for key in path[:-1]:
        current = current.setdefault(key, {})
    current[path[-1]] = value


def _drop(row: dict[str, Any], path: tuple[str, ...]) -> None:
    current: Any = row
    for key in path[:-1]:
        current = current.get(key)
        if not isinstance(current, dict):
            return
    current.pop(path[-1], None)


def _first(value: object) -> object:
    return value[0] if isinstance(value, (list, tuple)) else value


def _selected_row(selector: Mapping[str, object]) -> dict[str, Any]:
    """A row built so the selector matches it, as far as its pins allow."""

    row: dict[str, Any] = {}
    filters: dict[str, object] = {}
    for key, expected in selector.items():
        if key == "dimension_values" and isinstance(expected, Mapping):
            filters.update({name: _first(value) for name, value in expected.items()})
        elif key == ledger_targets.SOURCE_MEASURE_ID_BY_OPENING_YEAR:
            year, measure = next(iter(expected.items()))
            _put(row, ("period", "type"), "fiscal_year")
            _put(row, ("period", "value"), f"{year}-{(int(year) + 1) % 100:02d}")
            _put(row, ("observed_measure", "source_measure_id"), measure)
        elif key == ledger_targets.SOURCE_TABLE_BY_OPENING_YEAR:
            year, table = next(iter(expected.items()))
            _put(row, ("period", "type"), "fiscal_year")
            _put(row, ("period", "value"), f"{year}-{(int(year) + 1) % 100:02d}")
            _put(row, ("source", "source_table"), table)
    for key, expected in selector.items():
        if key == "dimensions" and isinstance(expected, Mapping):
            for name, value in expected.items():
                filters.setdefault(name, value)
        elif key == "dimensions" and isinstance(expected, (list, tuple)):
            for name in expected:
                filters.setdefault(name, "all")
        elif key in _FIELD_PATHS and expected not in (None, ""):
            _put(row, _FIELD_PATHS[key][0], _first(expected))
    if filters or "dimensions" in selector:
        row["filters"] = filters
    return row


def _rows_differing_in_one_field(
    selector: Mapping[str, object], selected: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    """Rows that each differ from the selected row in one field."""

    for key, expected in selector.items():
        if key not in _FIELD_PATHS or expected in (None, ""):
            continue
        primary, *others = _FIELD_PATHS[key]
        changed = copy.deepcopy(selected)
        _put(changed, primary, f"{_first(expected)}~other")
        yield changed
        missing = copy.deepcopy(selected)
        _drop(missing, primary)
        yield missing
        retyped = copy.deepcopy(selected)
        value = _first(expected)
        _put(retyped, primary, str(value) if not isinstance(value, str) else value)
        yield retyped
        for other in others:
            moved = copy.deepcopy(selected)
            _drop(moved, primary)
            _put(moved, other, _first(expected))
            yield moved
        if isinstance(expected, (list, tuple)):
            for member in expected[1:]:
                member_row = copy.deepcopy(selected)
                _put(member_row, primary, member)
                yield member_row
    filters = selected.get("filters")
    if isinstance(filters, dict):
        extra = copy.deepcopy(selected)
        extra["filters"]["another_dimension"] = "x"
        yield extra
        for name, value in filters.items():
            retyped = copy.deepcopy(selected)
            retyped["filters"][name] = str(value) if not isinstance(value, str) else 0
            yield retyped
        bare = copy.deepcopy(selected)
        bare.pop("filters")
        yield bare
    period = selected.get("period")
    if isinstance(period, dict) and period.get("type") == "fiscal_year":
        shifted = copy.deepcopy(selected)
        shifted["period"]["type"] = "calendar_year"
        yield shifted


def _distinct(selectors: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    seen: dict[str, Mapping[str, object]] = {}
    for selector in selectors:
        seen.setdefault(json.dumps(selector, sort_keys=True, default=repr), selector)
    return list(seen.values())


def _document_selectors(country: str, name: str) -> list[Mapping[str, object]]:
    document = json.loads((_BUILD / country / name).read_text())
    view = {
        key: value for key, value in document.items() if key in REFERENCE_DOCUMENT_KEYS
    }
    references = parse_reference_document(view, country=country)
    return [
        selector
        for reference in references
        for selector in reference_fact_selectors(reference)
    ]


@cache
def _committed_selectors(document: str) -> tuple[Mapping[str, object], ...]:
    if document == "uk national":
        references = load_country_spec("uk").target_references
    elif document == "uk local":
        references = load_country_spec("uk").local_target_references
    else:
        country, name = document.split(" ", 1)
        return tuple(_distinct(_document_selectors(country, name)))
    return tuple(
        _distinct(
            [
                selector
                for reference in references
                for selector in reference_fact_selectors(reference)
            ]
        )
    )


_COMMITTED_DOCUMENTS = (
    "uk national",
    "uk local",
    *(
        f"be {name}"
        for name in (
            "diagnostic_references.json",
            "holdout_references.json",
            "mass_references.json",
            "precal_references.json",
            "target_references.json",
        )
    ),
    *(
        f"nz {name}"
        for name in (
            "holdout_references.json",
            "mass_references.json",
            "precal_references.json",
            "target_references.json",
        )
    ),
)


# NZ calibrates to every reference it has, so its holdout list is empty and has
# no selector to match. The list is named here, not skipped when found empty, so
# that a list emptied by mistake still fails.
_EMPTY_DOCUMENTS = frozenset({"nz holdout_references.json"})


@pytest.mark.parametrize("document", sorted(_EMPTY_DOCUMENTS))
def test_a_document_named_as_empty_is_empty(document):
    country, name = document.split(" ", 1)
    resource = json.loads((_BUILD / country / name).read_text())
    assert resource["target_references"] == []


@pytest.mark.parametrize(
    "document",
    [name for name in _COMMITTED_DOCUMENTS if name not in _EMPTY_DOCUMENTS],
)
def test_every_committed_selector_is_matched_as_a_scan_matches(document):
    selectors = _committed_selectors(document)
    assert selectors, f"{document} has no selector"
    own_rows_matched = 0
    for start in range(0, len(selectors), _SELECTORS_PER_FILE):
        chunk = selectors[start : start + _SELECTORS_PER_FILE]
        rows: list[dict[str, Any]] = []
        for selector in chunk:
            selected = _selected_row(selector)
            own_rows_matched += _fact_matches_selector(selected, selector)
            rows.append(selected)
            rows.extend(_rows_differing_in_one_field(selector, selected))
        index = ledger_targets.LedgerFactIndex.build(rows)
        keep_fact = ledger_targets.selected_fact_filter(chunk)
        position_of = {id(row): position for position, row in enumerate(rows)}
        scanned = [_scan(rows, selector) for selector in chunk]
        for selector, expected in zip(chunk, scanned, strict=True):
            found = [position_of[id(row)] for row in index.matching(selector)]
            assert found == expected, selector
        kept = {position for positions in scanned for position in positions}
        assert [keep_fact(row) for row in rows] == [
            position in kept for position in range(len(rows))
        ], chunk
    # The rows are built to be selected: a builder that missed them would
    # compare two empty selections.
    assert own_rows_matched == len(selectors)

"""The UK builds read only the facts their references select (3.2 · 3).

``uk_fact_filter`` is what the UK loaders hand ``load_ledger_consumer_artifact``
as ``keep_fact``. A fact the national compile, a required diagnostic, the
local-area compile or the household total reads must survive it, or the
target it feeds stops compiling, or, for a diagnostic, is marked unavailable
without stopping the build.
"""

from __future__ import annotations

import json
from importlib import resources as importlib_resources

import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.ledger_targets import (
    LedgerTargetReference,
    _fact_matches_selector,
    reference_fact_selectors,
)
from microcosm.build.uk_runtime import ledger_targets as uk_targets


def _diagnostic_references() -> list[LedgerTargetReference]:
    contract = json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath(uk_targets.UK_POPULATION_TARGETS_RESOURCE)
        .read_text(encoding="utf-8")
    )
    declarations = contract["diagnostic_references"]
    return [
        LedgerTargetReference(**declarations[key]["reference"])
        for keys in uk_targets.UK_REQUIRED_TARGET_DIAGNOSTICS.values()
        for key in keys
    ]


def _selectors(references) -> list[dict]:
    return [
        dict(selector)
        for reference in references
        for selector in reference_fact_selectors(reference)
    ]


def _canonical(selectors) -> list[str]:
    return sorted(
        {json.dumps(dict(selector), sort_keys=True) for selector in selectors}
    )


def test_the_twelve_required_diagnostics_are_declared():
    assert len(_diagnostic_references()) == 12


def test_national_selectors_are_every_reference_and_required_diagnostic():
    spec = load_country_spec("uk")
    expected = _selectors(spec.target_references) + _selectors(_diagnostic_references())

    assert _canonical(uk_targets.uk_national_fact_selectors()) == _canonical(expected)


def test_local_selectors_are_every_local_reference():
    spec = load_country_spec("uk")

    assert _canonical(uk_targets.uk_local_fact_selectors()) == _canonical(
        _selectors(spec.local_target_references)
    )


def _fact_for(selector) -> dict:
    """A row the selector selects: each pinned field at its first value."""

    def first(value):
        return value[0] if isinstance(value, (list, tuple)) else value

    fact: dict = {
        "source": {"source_name": first(selector.get("source_name", "x"))},
        "observed_measure": {
            "source_concept": first(selector.get("source_concept", "x")),
        },
        "geography": {
            "level": first(selector.get("geography_level", "country")),
            "id": first(selector.get("geography_id", "K02000001")),
        },
        "entity": {"name": first(selector.get("entity_name", "person"))},
        "period": {"type": "fiscal_year", "value": "2025-26"},
        "value": 1.0,
    }
    if "source_measure_id" in selector:
        fact["observed_measure"]["source_measure_id"] = first(
            selector["source_measure_id"]
        )
    if "groupby_dimension" in selector:
        fact["layout"] = {"groupby_dimension": selector["groupby_dimension"]}
    if "dimension_values" in selector or "dimensions" in selector:
        fact["filters"] = {
            str(name): first(value)
            for name, value in dict(selector.get("dimension_values") or {}).items()
        }
    return fact


def test_the_national_filter_keeps_every_required_diagnostics_fact():
    """A diagnostic whose fact the loader dropped would read as unavailable."""

    keep_national = uk_targets.uk_fact_filter(national=True, local=False)
    for reference in _diagnostic_references():
        fact = _fact_for(reference.ledger_selector)
        assert _fact_matches_selector(fact, reference.ledger_selector), reference.name
        assert keep_national(fact), reference.name


def test_the_filters_keep_what_their_selectors_select_and_nothing_else():
    national = uk_targets.uk_national_fact_selectors()
    local = uk_targets.uk_local_fact_selectors()
    national_fact = _fact_for(national[0])
    local_fact = _fact_for(local[0])
    neither = {
        "source": {"source_name": "nobody"},
        "geography": {"level": "country", "id": "K02000001"},
        "period": {"type": "calendar_year", "value": 2025},
        "value": 1.0,
    }
    assert not any(_fact_matches_selector(neither, s) for s in (*national, *local))

    keep_national = uk_targets.uk_fact_filter(national=True, local=False)
    keep_local = uk_targets.uk_fact_filter(national=False, local=True)
    keep_both = uk_targets.uk_fact_filter(national=True, local=True)

    for keep_fact, lists in (
        (keep_national, (national,)),
        (keep_local, (local,)),
        (keep_both, (national, local)),
    ):
        for fact in (national_fact, local_fact, neither):
            assert keep_fact(fact) == any(
                _fact_matches_selector(fact, selector)
                for selectors in lists
                for selector in selectors
            )


def test_a_filter_needs_at_least_one_list():
    with pytest.raises(ValueError, match="national or local"):
        uk_targets.uk_fact_filter(national=False, local=False)


def _households_total_fact(period=2025, **overrides) -> dict:
    fact = {
        "concept_alignment": {"canonical_concept": "ons.households_total"},
        "geography": {"id": "K02000001", "level": "country"},
        "period": {"type": "calendar_year", "value": period},
        "dimensions": {},
        "value": 29_003_000.0,
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{period}",
    }
    fact.update(overrides)
    return fact


_HOUSEHOLDS_TOTAL_VARIANTS = {
    "the_total": _households_total_fact(),
    "another_year": _households_total_fact(2011),
    "year_as_text": _households_total_fact("2025"),
    "year_not_a_number": _households_total_fact("2025-26"),
    "year_missing": _households_total_fact(None),
    "another_concept": _households_total_fact(
        concept_alignment={"canonical_concept": "ons.average_household_size"}
    ),
    "no_concept": _households_total_fact(concept_alignment=None),
    "concept_not_a_mapping": _households_total_fact(concept_alignment="x"),
    "england": _households_total_fact(geography={"id": "E92000001"}),
    "no_geography": _households_total_fact(geography=None),
    "a_dimension": _households_total_fact(dimensions={"household_type": "lone"}),
    "fiscal_year": _households_total_fact(period=None)
    | {"period": {"type": "fiscal_year", "value": 2025}},
    "period_not_a_mapping": _households_total_fact() | {"period": 2025},
    "not_positive": _households_total_fact(value=0.0),
}


@pytest.mark.parametrize(
    "fact", _HOUSEHOLDS_TOTAL_VARIANTS.values(), ids=_HOUSEHOLDS_TOTAL_VARIANTS
)
def test_households_total_test_is_the_one_the_total_makes_at_any_period(fact):
    """True exactly when ``uk_ledger_households_total`` selects the fact at
    some period. The value is checked after selection, so a non-positive one
    is still selected."""

    def selected_at(period) -> bool:
        try:
            uk_targets.uk_ledger_households_total([fact], period=period)
        except ValueError as error:
            return "positive finite" in str(error)
        return True

    periods = (2011, 2021, 2024, 2025, 2026)
    assert uk_targets.is_uk_households_total_fact(fact) == any(
        selected_at(period) for period in periods
    )


@pytest.mark.parametrize(
    ("national", "local", "kept"),
    [(True, False, False), (False, True, True), (True, True, True)],
)
def test_the_household_total_is_kept_with_the_local_list(national, local, kept):
    """The full build reads the total beside the local compile; the national
    one reads it only if a national selector selects it."""

    fact = _households_total_fact()
    assert not any(
        _fact_matches_selector(fact, selector)
        for selector in uk_targets.uk_national_fact_selectors()
    )

    assert uk_targets.uk_fact_filter(national=national, local=local)(fact) is kept


def test_the_household_total_reads_the_same_rows_after_the_filter():
    facts = [
        _households_total_fact(2021),
        _households_total_fact(2025),
        _households_total_fact(2025, geography={"id": "E92000001"}),
    ]
    keep_fact = uk_targets.uk_fact_filter(national=True, local=True)

    kept = [fact for fact in facts if keep_fact(fact)]

    assert uk_targets.uk_ledger_households_total(kept, period=2025) == (
        uk_targets.uk_ledger_households_total(facts, period=2025)
    )

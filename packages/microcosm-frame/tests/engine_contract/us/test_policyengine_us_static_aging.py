"""The PolicyEngine-US adapter's series provenance on a small policyengine-core
parameter tree: the links each national total is followed through, and the
references each parameter's metadata block gives.

The tree is built here, so no test imports policyengine-us; the module lives
with the US engine tests because only that environment installs
policyengine-core.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.parameters.operations.get_parameter import get_parameter
from policyengine_core.parameters.operations.uprate_parameters import (
    get_uprating_dependency_name,
)

from microcosm.frame.adapters.policyengine_us import (
    _POPULATION_SERIES,
    series_provenance,
)

YEARS = (2024, 2025)
POPULATION_VALUES = {2024: 340.0, 2025: 343.4}
POPULATION_REFERENCES = [
    {"title": "CBO demographic outlook 2024", "href": "https://cbo.gov/59697"},
    {"title": "CBO demographic outlook 2025", "href": "https://cbo.gov/60875"},
]
SOI_WAGES = "calibration.gov.irs.soi.wages"
SOI_DIVIDENDS = "calibration.gov.irs.soi.dividends"
CBO_WAGES = "calibration.gov.cbo.wages"
CBO_REFERENCE = {"title": "CBO baseline", "href": "https://cbo.gov/baseline"}


def _system(
    parameters: dict[str, dict[str, Any]],
    dated_values: dict[str, dict[str, Any]] | None = None,
) -> SimpleNamespace:
    """A system whose tree holds ``parameters`` (path to metadata block), with
    ``dated_values`` where given and one value otherwise, and the population
    series."""
    root = ParameterNode("root", data={})

    def add(path: str, metadata: dict[str, Any], values: dict[str, Any]) -> None:
        node = root
        parts = path.split(".")
        for part in parts[:-1]:
            if part not in node.children:
                node.add_child(part, ParameterNode(part, data={}))
            node = node.children[part]
        node.add_child(
            parts[-1], Parameter(path, data={"values": values, "metadata": metadata})
        )

    add(
        _POPULATION_SERIES,
        {"unit": "person", "reference": POPULATION_REFERENCES},
        {
            f"{year}-01-01": {"value": value}
            for year, value in POPULATION_VALUES.items()
        },
    )
    for path, metadata in parameters.items():
        dated = (dated_values or {}).get(path, {"2024-01-01": {"value": 1.0}})
        add(path, metadata, dated)
    return SimpleNamespace(parameters=root)


def test_chains_list_each_parameter_and_its_references_once() -> None:
    system = _system(
        {
            SOI_WAGES: {"uprating": CBO_WAGES, "reference": "SOI table 1.4"},
            SOI_DIVIDENDS: {
                "uprating": CBO_WAGES,
                "reference": ["SOI table 1.4A", {"title": "SOI dividends"}],
            },
            CBO_WAGES: {"reference": [CBO_REFERENCE]},
        }
    )
    assert series_provenance([SOI_WAGES, SOI_DIVIDENDS], YEARS, system=system) == {
        "population_series": _POPULATION_SERIES,
        "population": POPULATION_VALUES,
        "series": {
            SOI_WAGES: [SOI_WAGES, CBO_WAGES],
            SOI_DIVIDENDS: [SOI_DIVIDENDS, CBO_WAGES],
        },
        # Both chains meet the CBO series; its reference is listed once.
        "references": {
            SOI_WAGES: ["SOI table 1.4"],
            SOI_DIVIDENDS: ["SOI table 1.4A", {"title": "SOI dividends"}],
            CBO_WAGES: [CBO_REFERENCE],
            _POPULATION_SERIES: POPULATION_REFERENCES,
        },
    }


@pytest.mark.parametrize(
    ("metadata", "references"),
    [
        ({"reference": "SOI table 1.4"}, ["SOI table 1.4"]),
        ({"reference": CBO_REFERENCE}, [CBO_REFERENCE]),
        ({"reference": {**CBO_REFERENCE, "note": "extra"}}, [CBO_REFERENCE]),
        ({"reference": {"title": "Only a title"}}, [{"title": "Only a title"}]),
        (
            {"reference": {"publisher": "CBO", "year": 2025}},
            [{"publisher": "CBO", "year": "2025"}],
        ),
        (
            {"reference": ["SOI table 1.4", CBO_REFERENCE]},
            ["SOI table 1.4", CBO_REFERENCE],
        ),
        ({"reference": None}, []),
        ({}, []),
    ],
    ids=[
        "text",
        "title-and-href",
        "other-keys-dropped",
        "title-only",
        "neither-keeps-every-key",
        "list",
        "none",
        "missing",
    ],
)
def test_references_come_from_the_metadata_block(metadata, references) -> None:
    provenance = series_provenance(
        [CBO_WAGES], YEARS, system=_system({CBO_WAGES: metadata})
    )
    assert provenance["references"][CBO_WAGES] == references


def test_references_on_single_values_are_not_collected() -> None:
    system = _system(
        {CBO_WAGES: {}},
        {
            CBO_WAGES: {
                "2024-01-01": {"value": 1.0, "metadata": {"reference": "value only"}}
            }
        },
    )
    parameter = get_parameter(system.parameters, CBO_WAGES)
    assert parameter.values_list[0].metadata == {"reference": "value only"}
    provenance = series_provenance([CBO_WAGES], YEARS, system=system)
    assert provenance["references"][CBO_WAGES] == []


@pytest.mark.parametrize(
    ("uprating", "chain"),
    [
        (CBO_WAGES, [SOI_WAGES, CBO_WAGES]),
        (
            {"parameter": CBO_WAGES, "rounding": {"type": "nearest"}},
            [SOI_WAGES, CBO_WAGES],
        ),
        ("self", [SOI_WAGES]),
        ({"parameter": "self"}, [SOI_WAGES]),
    ],
    ids=["path", "mapping", "self", "mapping-self"],
)
def test_uprating_is_read_as_policyengine_core_reads_it(uprating, chain) -> None:
    system = _system(
        {
            SOI_WAGES: {"uprating": uprating},
            CBO_WAGES: {"reference": [CBO_REFERENCE]},
        }
    )
    provenance = series_provenance([SOI_WAGES], YEARS, system=system)
    assert provenance["series"] == {SOI_WAGES: chain}
    # The link policyengine-core itself uprates the parameter by.
    dependency = get_uprating_dependency_name(
        get_parameter(system.parameters, SOI_WAGES)
    )
    assert chain[1:] == ([dependency] if dependency else [])
    assert set(provenance["references"]) == {*chain, _POPULATION_SERIES}


def test_derived_per_capita_series_links_to_its_total() -> None:
    """A total uprated by a ``_per_capita`` series PolicyEngine-US derives
    reaches the derived series' source total and that total's references."""
    per_capita = f"{SOI_DIVIDENDS}_per_capita"
    system = _system(
        {
            SOI_WAGES: {"uprating": per_capita},
            per_capita: {"derived_from": SOI_DIVIDENDS},
            SOI_DIVIDENDS: {"uprating": CBO_WAGES, "reference": "SOI table 1.4A"},
            CBO_WAGES: {"reference": [CBO_REFERENCE]},
        }
    )
    provenance = series_provenance([SOI_WAGES], YEARS, system=system)
    assert provenance["series"] == {
        SOI_WAGES: [SOI_WAGES, per_capita, SOI_DIVIDENDS, CBO_WAGES]
    }
    assert provenance["references"] == {
        SOI_WAGES: [],
        per_capita: [],
        SOI_DIVIDENDS: ["SOI table 1.4A"],
        CBO_WAGES: [CBO_REFERENCE],
        _POPULATION_SERIES: POPULATION_REFERENCES,
    }


def test_uprating_wins_over_derived_from() -> None:
    system = _system(
        {
            SOI_WAGES: {"uprating": CBO_WAGES, "derived_from": SOI_DIVIDENDS},
            SOI_DIVIDENDS: {},
            CBO_WAGES: {},
        }
    )
    provenance = series_provenance([SOI_WAGES], YEARS, system=system)
    assert provenance["series"] == {SOI_WAGES: [SOI_WAGES, CBO_WAGES]}


@pytest.mark.parametrize(
    "metadata",
    [
        {"uprating": {}},
        {"uprating": {"rounding": {"type": "nearest"}}},
        {"uprating": {"parameter": 3}},
        {"uprating": ""},
        {"uprating": 3},
        {"derived_from": ""},
        {"derived_from": {"parameter": CBO_WAGES}},
    ],
    ids=[
        "empty-mapping",
        "mapping-without-parameter",
        "mapping-with-number",
        "empty-text",
        "number",
        "derived-from-empty-text",
        "derived-from-mapping",
    ],
)
def test_a_link_that_names_no_parameter_path_raises(metadata) -> None:
    system = _system({SOI_WAGES: metadata, CBO_WAGES: {}})
    with pytest.raises(ValueError, match=re.escape(repr(SOI_WAGES))):
        series_provenance([SOI_WAGES], YEARS, system=system)


@pytest.mark.parametrize(
    ("parameters", "cycle"),
    [
        (
            {
                SOI_WAGES: {"uprating": CBO_WAGES},
                CBO_WAGES: {"uprating": {"parameter": SOI_WAGES}},
            },
            f"{SOI_WAGES} -> {CBO_WAGES} -> {SOI_WAGES}",
        ),
        ({SOI_WAGES: {"uprating": SOI_WAGES}}, f"{SOI_WAGES} -> {SOI_WAGES}"),
    ],
    ids=["two-parameters", "own-path"],
)
def test_a_cycle_raises(parameters, cycle) -> None:
    with pytest.raises(ValueError, match=re.escape(cycle)):
        series_provenance([SOI_WAGES], YEARS, system=_system(parameters))

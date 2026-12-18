"""Exercise the packaged NZ unit rule in CREATE with synthetic H5 and toy facts.

Only the rule and its digest change from the toy node. No donor profile or graph.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport import compose
from microcosm.build.transport.population_kernels import TRANSPORT_CREATE
from microcosm.graph import KernelContext
from test_support.microcosm_build.transport_graph import canonical_text
from test_support.microcosm_build.transport_population import (
    create_node,
    write_population_sources,
)


def _shared_dwelling(tables, hours):
    tables["household"] = pd.DataFrame(
        {"household_id": [90], "household_weight": [1.0]}
    )
    # The teen's parents occupy lines 2 and 5. Reading those as row numbers
    # would instead point to the other couple in the original order.
    tables["person"] = pd.DataFrame(
        {
            "person_id": [21, 11, 31, 22, 12],
            "person_household_id": 90,
            "age": [40, 53, 16, 45, 48],
            "is_household_head": [False, False, False, False, True],
            "A_LINENO": [2, 1, 3, 5, 4],
            "A_SPOUSE": [5, 0, 0, 2, 0],
            "PECOHAB": [-1, 4, -1, -1, 1],
            "PEPAR1": [-1, -1, 2, -1, -1],
            "PEPAR2": [-1, -1, 5, -1, -1],
            "weekly_hours_worked_before_lsr": [0, 0, hours, 0, 0],
            "employment_income_before_lsr": 0.0,
            "bank_account_assets": 0.0,
            "stock_assets": 0.0,
            "bond_assets": 0.0,
        }
    )


def _nz_node(toy):
    spec = compose.load_transport_spec("nz")
    resources = spec["resources"]
    nodes = resources["transport_graph"]["nodes"]
    (create,) = (node for node in nodes if node["id"] == "nz.create")
    assert create["kernel"] == TRANSPORT_CREATE.ref
    params = create["params"]
    selector = {"resource": "benefit_unit_rule", "path": []}
    assert params["unit_rule"] == {**selector, "encoding": "json"}
    assert params["unit_rule_sha256"] == {**selector, "encoding": "sha256"}
    name = params["unit_rule"]["resource"]
    return replace(
        toy,
        params={
            **toy.params,
            "unit_rule": canonical_text(resources[name]),
            "unit_rule_sha256": spec["resource_hashes"][name],
        },
    )


def _check_create(node, sources, hours, *, teen_family, heads, independent):
    result = TRANSPORT_CREATE.run(
        KernelContext(
            node=node,
            tables={},
            weights={},
            strata=pd.Series(dtype=object),
            params=node.params,
            rng=np.random.default_rng(0),
            sources={"donor": sources.donor, "facts": sources.facts},
        )
    )
    household = result.frame.table("household").set_index("household_id")
    assert household["reference_person_id"].to_dict() == {90: 12}
    person = result.frame.person.set_index("person_id")
    assert person.index.is_unique
    assert person["person_household_id"].eq(90).all()
    assert person["partner_person_id"].dropna().to_dict() == {
        11: 12,
        12: 11,
        21: 22,
        22: 21,
    }
    assert person["parent_1_person_id"].dropna().to_dict() == {31: 21}
    assert person["parent_2_person_id"].dropna().to_dict() == {31: 22}
    assert person.at[31, "age"] == 16
    assert person.at[31, "usual_weekly_hours"] == hours
    assert person.at[31, "employment_income"] == 0

    # Reference person 12 outranks older partner 11. In the other couple,
    # older partner 22 outranks 21 despite having the larger ID and later line.
    family = result.frame.table("family").set_index("family_id")
    assert family["family_head_person_id"].to_dict() == heads
    assert family["family_household_id"].eq(90).all()
    assert person["person_family_id"].to_dict() == {
        11: 12,
        12: 12,
        21: 22,
        22: 22,
        31: teen_family,
    }
    assert len(family) == result.receipt["n_units"] == len(heads)
    diagnostics = result.receipt["unit_construction"]
    assert diagnostics["hours_independent_children"] == independent


@pytest.mark.parametrize(
    "permutation", [None, (3, 4, 0, 2, 1)], ids=["original", "shuffled"]
)
@pytest.mark.parametrize(
    "hours, teen_family, heads, independent",
    [(29, 22, {12: 12, 22: 22}, 0), (30, 31, {12: 12, 22: 22, 31: 31}, 1)],
)
def test_nz_create_hours_and_heads_across_roster_orders(
    tmp_path: Path, permutation, hours, teen_family, heads, independent
) -> None:
    """Only the NZ rule gives the teen a separate unit at 30 hours."""
    sources = write_population_sources(
        tmp_path / "sources",
        edit_tables=lambda tables: _shared_dwelling(tables, hours),
        permutation=permutation,
    )
    toy = create_node(sources)
    _check_create(
        toy, sources, hours, teen_family=22, heads={12: 12, 22: 22}, independent=0
    )
    _check_create(
        _nz_node(toy),
        sources,
        hours,
        teen_family=teen_family,
        heads=heads,
        independent=independent,
    )

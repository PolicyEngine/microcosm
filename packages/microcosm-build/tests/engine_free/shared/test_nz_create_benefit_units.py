"""NZ benefit units through CREATE on a synthetic roster and toy mass facts.

Only the unit rule comes from the NZ package. No donor profile or graph run.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.transport import compose
from microcosm.build.transport.population_kernels import TRANSPORT_CREATE
from microcosm.graph import KernelContext
from test_support.microcosm_build.transport_graph import canonical_text
from test_support.microcosm_build.transport_population import (
    create_node,
    digest,
    write_population_sources,
)


def _shared_dwelling(tables):
    # Lines 1 and 2 are unrelated flatmates. Spouses on lines 3 and 5
    # share with cohabitants on lines 4 and 6 and the latter's children.
    tables["household"] = pd.DataFrame(
        {"household_id": [90], "household_weight": [1.0]}
    )
    tables["person"] = pd.DataFrame(
        {
            "person_id": [11, 12, 21, 31, 22, 32, 41, 42],
            "person_household_id": 90,
            "age": [35, 34, 50, 48, 47, 46, 18, 17],
            "is_household_head": [True] + [False] * 7,
            "A_LINENO": [1, 2, 3, 4, 5, 6, 7, 8],
            "A_SPOUSE": [0, 0, 5, 0, 3, 0, 0, 0],
            "PECOHAB": [-1, -1, -1, 6, -1, 4, -1, -1],
            "PEPAR1": [-1, -1, -1, -1, -1, -1, 4, 4],
            "PEPAR2": [-1, -1, -1, -1, -1, -1, 6, 6],
            "employment_income_before_lsr": 0.0,
            "weekly_hours_worked_before_lsr": 0,
            "bank_account_assets": 0.0,
            "stock_assets": 0.0,
            "bond_assets": 0.0,
        }
    )


def test_nz_create_assigns_benefit_units_in_a_shared_dwelling(tmp_path: Path) -> None:
    """Check the exact family of each person, including siblings aged 17 and 18."""
    resources = compose.load_transport_spec("nz")["resources"]
    nodes = resources["transport_graph"]["nodes"]
    (create,) = (node for node in nodes if node["id"] == "nz.create")
    assert create["kernel"] == TRANSPORT_CREATE.ref
    params = create["params"]
    selector = {"resource": "benefit_unit_rule", "path": []}
    assert params["unit_rule"] == {**selector, "encoding": "json"}
    assert params["unit_rule_sha256"] == {**selector, "encoding": "sha256"}
    rule = resources[params["unit_rule"]["resource"]]

    sources = write_population_sources(
        tmp_path / "sources", edit_tables=_shared_dwelling
    )
    node = create_node(sources)
    node = replace(
        node,
        params={
            **node.params,
            "unit_rule": canonical_text(rule),
            "unit_rule_sha256": digest(rule),
        },
    )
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
    assert household["reference_person_id"].to_dict() == {90: 11}
    person = result.frame.person.set_index("person_id")
    assert person.index.is_unique
    assert person["person_household_id"].eq(90).all()
    assert person["partner_person_id"].dropna().to_dict() == {
        21: 22,
        22: 21,
        31: 32,
        32: 31,
    }
    assert person["parent_1_person_id"].dropna().to_dict() == {41: 31, 42: 31}
    assert person["parent_2_person_id"].dropna().to_dict() == {41: 32, 42: 32}
    siblings = person.loc[[41, 42]]
    assert siblings["age"].to_dict() == {41: 18, 42: 17}
    assert siblings["employment_income"].to_dict() == {41: 0, 42: 0}
    assert siblings["usual_weekly_hours"].to_dict() == {41: 0, 42: 0}

    # Each couple's older partner heads its unit. Only the younger sibling joins.
    assert person["person_family_id"].to_dict() == {
        11: 11,
        12: 12,
        21: 21,
        22: 21,
        31: 31,
        32: 31,
        41: 41,
        42: 31,
    }
    family = result.frame.table("family").set_index("family_id")
    assert len(family) == result.receipt["n_units"] == 5
    assert set(family.index) == {11, 12, 21, 31, 41}
    assert family["family_household_id"].eq(90).all()
    assert family["family_head_person_id"].eq(family.index).all()

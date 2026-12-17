"""Six households, their targets and the staging summary for the ACS local
release's real-engine materialize tests.

``engine_workflow/us/test_us_acs_local_materialize_chunks.py`` compares chunk
and batch sizes on them, and
``engine_workflow/us/test_us_acs_local_materialize_pool_chunks.py`` compares
worker counts; each file runs in its own pytest process, so the US engine job
can run them side by side.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from microcosm.build.cross_grain import PARENT_KEY
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    ACA_INPUTS,
    _soi,
    _spec,
)

#: (household_id, state_fips, congressional_district_geoid). District 602
#: has two households, every other district one.
_HOUSEHOLDS = (
    (1, 6, 601),
    (2, 6, 602),
    (3, 36, 3601),
    (4, 6, 602),
    (5, 24, 2401),
    (6, 36, 3602),
)
#: (household_id, tax_unit_id, marital_unit_id, age,
#: employment_income_before_lsr, taxable_interest_income). Married couples
#: share a marital unit; NaN is a registered null the fill sets to 0.
_PERSONS = (
    (1, 10, 101, 34.0, 18_000.0, 0.0),
    (1, 10, 102, 6.0, 0.0, 0.0),
    (1, 10, 103, 3.0, 0.0, 0.0),
    (2, 20, 201, 45.0, 210_000.0, 4_000.0),
    (2, 20, 201, 43.0, 95_000.0, np.nan),
    (3, 30, 301, 71.0, 0.0, 12_000.0),
    (3, 31, 302, 24.0, 9_000.0, 0.0),
    (4, 40, 401, 29.0, 0.0, 0.0),
    (4, 40, 402, 1.0, 0.0, 0.0),
    (5, 50, 501, 52.0, 64_000.0, 300.0),
    (5, 50, 501, 50.0, 31_000.0, 0.0),
    (5, 50, 502, 15.0, 2_000.0, 0.0),
    (6, 60, 601, 27.0, 26_000.0, 0.0),
    (6, 60, 601, 26.0, 12_000.0, 0.0),
    (6, 60, 602, 2.0, 0.0, 0.0),
)
_DISTRICTS = (
    ("06", "601"),
    ("06", "602"),
    ("36", "3601"),
    ("36", "3602"),
    ("24", "2401"),
)


def _frame() -> Frame:
    """Six households in three states and five districts; every group nests
    in its household, and one household holds two tax units."""

    persons = pd.DataFrame(
        {
            "person_id": np.arange(1, len(_PERSONS) + 1, dtype="int64"),
            "person_household_id": np.asarray([row[0] for row in _PERSONS], "int64"),
            "person_tax_unit_id": np.asarray([row[1] for row in _PERSONS], "int64"),
            "person_spm_unit_id": np.asarray(
                [row[0] * 100 for row in _PERSONS], "int64"
            ),
            "person_family_id": np.asarray(
                [row[0] * 1000 for row in _PERSONS], "int64"
            ),
            "person_marital_unit_id": np.asarray([row[2] for row in _PERSONS], "int64"),
            "age": np.asarray([row[3] for row in _PERSONS]),
            "employment_income_before_lsr": np.asarray([row[4] for row in _PERSONS]),
            "taxable_interest_income": np.asarray([row[5] for row in _PERSONS]),
        }
    )
    tables = {"person": persons}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = np.unique(persons[f"person_{entity}_id"].to_numpy())
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    # District 3601 needs a return below $50k. The retiree files voluntarily
    # on $12k of interest, while unit 31 in the same household does not.
    tables["tax_unit"] = tables["tax_unit"].assign(**ACA_INPUTS)
    tables["tax_unit"]["would_file_taxes_voluntarily"] = tables["tax_unit"][
        "tax_unit_id"
    ].eq(30)
    tables["household"] = pd.DataFrame(
        {
            "household_id": np.asarray([row[0] for row in _HOUSEHOLDS], "int64"),
            "state_fips": np.asarray([row[1] for row in _HOUSEHOLDS], "int64"),
            "congressional_district_geoid": np.asarray(
                [row[2] for row in _HOUSEHOLDS], "int64"
            ),
        }
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.arange(1.0, len(_HOUSEHOLDS) + 1), WeightKind.DESIGN)},
    )


def _admin_variable(name, family, base_variable, **metadata):
    return _spec(
        name,
        family,
        {
            "materializer": "policyengine_variable",
            "base_variable": base_variable,
            **metadata,
        },
    )


def _specs() -> tuple:
    specs = [
        _admin_variable(
            "snap_ca", "usda_snap", "snap", measure_mode="sum", state_fips="06"
        ),
        _admin_variable(
            "snap_households_ny",
            "usda_snap",
            "snap",
            measure_mode="indicator_sum",
            indicator_map_to="household",
            state_fips="36",
        ),
        _admin_variable(
            "medicaid_enrollment_ca",
            "cms_medicaid",
            "medicaid_enrolled",
            measure_mode="indicator_sum",
            state_fips="06",
            target_role="medicaid_enrollment",
        ),
    ]
    for state in ("06", "36", "24"):
        specs += [
            _soi(f"state_{state}_agi", "adjusted_gross_income", state_fips=state),
            _soi(f"state_{state}_returns", "count", state_fips=state),
        ]
    for state, district in _DISTRICTS:
        located = {"state_fips": state, "congressional_district_geoid": district}
        specs += [
            _soi(
                f"cd_{district}_agi",
                "adjusted_gross_income",
                **{PARENT_KEY: f"state_{state}_agi"},
                **located,
            ),
            _soi(
                f"cd_{district}_returns",
                "count",
                **{PARENT_KEY: f"state_{state}_returns"},
                **located,
            ),
            _soi(
                f"cd_{district}_agi_under_50k_returns",
                "count",
                agi_lower_bound="1",
                agi_upper_bound="50000",
                **located,
            ),
            _soi(f"cd_{district}_eitc", "eitc", **located),
            _soi(
                f"cd_{district}_joint_wages",
                "employment_income",
                filing_status="Married Filing Jointly/Surviving Spouse",
                **located,
            ),
        ]
    return tuple(specs)


def _summary(tmp_path):
    path = tmp_path / "staging.summary.json"
    path.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {
                        "entity": "person",
                        "column": "taxable_interest_income",
                        "missing_rows": 1,
                        "rows": len(_PERSONS),
                    }
                ]
            }
        )
    )
    return path

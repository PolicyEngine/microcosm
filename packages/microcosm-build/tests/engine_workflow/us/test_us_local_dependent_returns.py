"""Local SOI rows and the separate minimum-support pass count the same returns."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_acs_local_release_tool import (
    load_tool_module,
    staging_households_of,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    ACA_INPUTS,
    _load_builder_module,
    _soi,
)


def _homes():
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 7),
            "person_household_id": [1, 1, 2, 2, 3, 3],
            "person_tax_unit_id": [10, 10, 20, 20, 30, 30],
            "person_spm_unit_id": [1, 1, 2, 2, 3, 3],
            "person_family_id": [1, 1, 2, 2, 3, 3],
            "person_marital_unit_id": np.arange(1, 7),
            "tax_unit_role_input": ["HEAD", "DEPENDENT"] * 3,
            "age": [42, 17] * 3,
            "employment_income_before_lsr": [60000, 18000, 50000, 5000, 0, 20000],
        }
    )
    tables = {"person": person}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit", "household"):
        key = f"{entity}_id"
        tables[entity] = pd.DataFrame({key: person[f"person_{key}"].unique()})
    tables["household"] = tables["household"].assign(
        state_fips=[48, 48, 12],
        county_fips=[48201, 48113, 12001],
        congressional_district_geoid=[4807, 4832, 1203],
    )
    tables["tax_unit"] = tables["tax_unit"].assign(
        **ACA_INPUTS, would_file_taxes_voluntarily=False
    )
    return Frame(
        tables, US_SCHEMA, {"household": Weights(np.ones(3), WeightKind.DESIGN)}
    )


def test_local_dependent_agi(tmp_path):
    local = load_tool_module()
    frame = _homes()
    households = frame.table("household")
    agi = "adjusted_gross_income"
    state = _soi("texas", agi, state_fips="48")
    districts = [
        _soi(code, agi, congressional_district_geoid=code, cross_grain_parent="texas")
        for code in ("4807", "4832")
    ]
    plan = local.cd_surface.plan_district_split([state, *districts])
    chunk = SimpleNamespace(
        chunk_index=0, low=0, household_ids=households.household_id, frame=frame
    )
    result = local._materialize_chunk(
        _load_builder_module(),
        plan,
        chunk,
        batch=3,
        refuse_population_aggregates=True,
        dependent_voluntary_filing_share=1.0,
    )
    assembler = local.cd_surface.SparseTargetAssembler(plan.n_rows, 3)
    assembler.add_parts(result.matrix_parts)
    matrix = assembler.to_csr()
    # The first dependent must file. The second volunteers for a refund.
    np.testing.assert_array_equal(
        matrix.toarray(), [[78000, 55000, 0], [78000, 0, 0], [0, 55000, 0]]
    )
    counties = [
        _soi(code, agi, county_fips=code, cross_grain_parent="texas")
        for code in ("48113", "48201")
    ]
    rows = local.county_surface.split_state_rows(
        [state], matrix[:1], counties, households
    )
    np.testing.assert_array_equal(rows.toarray(), [[0, 55000, 0], [78000, 0, 0]])

    with staging_households_of(local, frame, tmp_path) as (staging, path):
        support = local._household_agi(
            frame,
            staging,
            tmp_path / "summary.json",
            staging_h5=path,
            summary={
                "reviewed_engine_input_nulls": [
                    {
                        "entity": "person",
                        "column": "taxable_interest_income",
                        "missing_rows": 0,
                        "rows": 6,
                    }
                ]
            },
            dependent_voluntary_filing_share=1.0,
        )
    # County support also sees the Florida return with a non-filing parent.
    np.testing.assert_array_equal(support, [78000, 55000, 20000])

"""ACS local staging transfers the federal subset and counts public dollars once."""

import pandas as pd

from microcosm.build.us_runtime.acs_local_income import (
    ACS_LOCAL_ALIGNED_RETIREMENT_DONOR_COMPONENTS,
    ACS_LOCAL_INCOME_SHARED_RETIREMENT_COMPONENTS,
    ACS_LOCAL_INCOME_TRANSFER_COLUMNS,
)
from microcosm.build.us_runtime.acs_local_start_receipts import acs_local_start_receipts
from microcosm.build.us_runtime.acs_local_tax_scale_predictors import (
    acs_local_tax_scale_split_plan,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import (
    declared_acs_transfer_target_families,
)

PUBLIC = "taxable_public_pension_income"
FEDERAL = "taxable_federal_pension_income"


def test_local_tax_call_carries_both_pension_leaves_once() -> None:
    tax, other = acs_local_tax_scale_split_plan(declared_acs_transfer_target_families())
    assert {PUBLIC, FEDERAL} <= set(tax["person"]["puf_tax_itemization"])
    assert all(FEDERAL not in columns for columns in other["person"].values())
    assert FEDERAL in ACS_LOCAL_INCOME_SHARED_RETIREMENT_COMPONENTS
    assert FEDERAL not in ACS_LOCAL_INCOME_TRANSFER_COLUMNS
    assert FEDERAL not in ACS_LOCAL_ALIGNED_RETIREMENT_DONOR_COMPONENTS


def test_local_receipts_report_federal_dollars_outside_the_retirement_sum() -> None:
    receipts = acs_local_start_receipts(
        person=pd.DataFrame(
            {
                "person_household_id": [1],
                "person_tax_unit_id": [1],
                "age": [67],
                "person_spine": [ACS_2024_1YR_SPINE],
                PUBLIC: [800.0],
                FEDERAL: [200.0],
            }
        ),
        tax_unit=pd.DataFrame({"tax_unit_id": [1]}),
        household=pd.DataFrame({"household_id": [1], "state_fips": [18]}),
        household_weights=[3.0],
    )
    transferred = receipts["transferred_inputs"]["by_spine"][ACS_2024_1YR_SPINE]
    assert transferred[FEDERAL]["weighted_total"] == 600
    sums = receipts["survey_answers"]["donor_component_sums"]
    retirement = sums["by_spine"][ACS_2024_1YR_SPINE]["acs_retirement_income"]
    assert retirement["weighted_total"] == 2_400

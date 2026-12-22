"""The ISA subscriptions stage's memory at a build's size.

The stage writes five columns to the person table and nothing else. It used to
deep-copy the person, benefit-unit and household tables first; now it takes
the person table from ``copy_for_pandas_writes`` and passes the other two on as
they are, so above its input it holds only the columns it writes, the table of
recipients it reads its cells from and what its donor matching allocates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import isa_subscriptions as stage
from microcosm.build.uk_runtime.cgt_imputation import (
    UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS,
)
from microcosm.build.uk_runtime.hmrc_isa_statistics import load_hmrc_isa_statistics
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.frame import Frame
from test_support.microcosm_build.traced_memory import (
    column_bytes,
    column_kinds,
    traced_peak_bytes,
    with_columns_of_kinds,
)
from test_support.microcosm_build.uk_isa_statistics import (
    isa_stage_spec,
    synthetic_isa_statistics_payload,
    synthetic_was_isa_tabs,
)

# The number, true-or-false and text columns each table holds when this stage
# runs: the outputs of every node before it in ``uk_spine_graph(source_mode=
# "split")``.
_BUILD_COLUMNS = {
    "person": {"number": 141, "flag": 44, "text": 25},
    "benunit": {"number": 12, "flag": 14, "text": 2},
    "household": {"number": 108, "flag": 14, "text": 24},
}
# Twenty households with the one-copy build's people and benefit units for each
# household (2.15 and 1.16: ``entity_row_counts`` in
# ``uk/spine_candidate_acceptance.json``), as the people of each benefit unit.
_HOUSEHOLD_SHAPES = ((1,),) * 8 + ((2,),) * 6 + ((3,),) * 2 + ((2, 2),) * 3 + ((5,),)
_REGIONS = np.asarray(sorted(stage._REGION_ROW), dtype=object)


class _UKEngine:
    country = "uk"


def _build_sized_frame(*, people: int) -> Frame:
    """Tables with the one-copy build's columns, holding about ``people`` people.

    Three in four households hold a cash ISA and two in five a stocks and
    shares ISA, and one adult in ten under 40 holds a Lifetime ISA.
    """

    people_of_shapes = sum(sum(shape) for shape in _HOUSEHOLD_SHAPES)
    households = people // people_of_shapes * len(_HOUSEHOLD_SHAPES)
    household_ids = np.arange(1, households + 1, dtype=np.int64)
    shapes = [
        _HOUSEHOLD_SHAPES[row % len(_HOUSEHOLD_SHAPES)] for row in range(households)
    ]
    unit_household = np.repeat(household_ids, [len(shape) for shape in shapes])
    unit_sizes = np.array([size for shape in shapes for size in shape])
    unit_ids = np.arange(1, len(unit_sizes) + 1, dtype=np.int64)
    person_unit = np.repeat(unit_ids, unit_sizes)
    person_count = len(person_unit)
    values = np.random.default_rng(35)
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            stage.HOUSEHOLD_CASH: np.where(
                values.random(households) < 0.75,
                values.integers(100, 80_000, households),
                0,
            ).astype(float),
            stage.HOUSEHOLD_STOCKS_AND_SHARES: np.where(
                values.random(households) < 0.4,
                values.integers(100, 150_000, households),
                0,
            ).astype(float),
            "region": pd.array(values.choice(_REGIONS, households), dtype="str"),
        }
    )
    ages = values.integers(16, 90, person_count).astype(float)
    holds_lifetime_isa = (values.random(person_count) < 0.1) & (ages < 40)
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, person_count + 1, dtype=np.int64),
            "person_benunit_id": person_unit,
            "person_household_id": unit_household[person_unit - 1],
            "age": ages,
            "gender": pd.array(
                values.choice(
                    np.asarray(["MALE", "FEMALE"], dtype=object), person_count
                ),
                dtype="str",
            ),
            stage.LIFETIME_ISA_HOLDER: holds_lifetime_isa,
            stage.LIFETIME_ISA_BALANCE: np.where(
                holds_lifetime_isa, values.uniform(100, 20_000, person_count), 0.0
            ),
            **dict.fromkeys(UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS, 0.0),
        }
    )
    person["employment_income"] = values.lognormal(10.3, 0.9, person_count)
    tables = {
        "person": person,
        "benunit": pd.DataFrame({"benunit_id": unit_ids}),
        "household": household,
    }
    for entity, counts in _BUILD_COLUMNS.items():
        tables[entity] = with_columns_of_kinds(
            tables[entity], counts, values=values, prefix=entity
        )
    return uk_national_frame(
        **tables,
        household_weights=values.uniform(0.05, 0.25, households),
        time_period="2024",
    )


def _transform() -> stage.UKISASubscriptionsStageTransform:
    household, person = synthetic_was_isa_tabs()
    return stage.UKISASubscriptionsStageTransform(
        stage=isa_stage_spec(),
        engine=_UKEngine(),
        donor_household=household,
        donor_person=person,
        statistics=load_hmrc_isa_statistics(
            payload=synthetic_isa_statistics_payload(), verify_feed_identity=False
        ),
    )


def test_stage_needs_a_fifth_of_its_input_above_it_at_its_peak() -> None:
    """The stage's own memory, with the build's columns, at 200,000 people.

    The stage cleans its donor survey and matches each household to a donor
    on every call; that memory doesn't grow with the input. A run on a
    frame of 2,000 people measures it, and the limit is a fifth of the input
    tables above it.
    """

    transform = _transform()
    small_frame = _build_sized_frame(people=2_000)
    transform(small_frame)  # loads what the first call loads, outside the measurement
    small_peak, _ = traced_peak_bytes(transform, small_frame)
    frame = _build_sized_frame(people=200_000)
    tables = [frame.table(entity) for entity in _BUILD_COLUMNS]
    assert [column_kinds(table) for table in tables] == list(_BUILD_COLUMNS.values())
    assert len(tables[0]) == pytest.approx(200_000, rel=0.01)
    input_bytes = column_bytes(tables)

    peak, result = traced_peak_bytes(transform, frame)

    assert result.table("person")[stage.CASH_SUBSCRIPTIONS].gt(0).any()
    share = (peak - small_peak) / input_bytes
    assert share <= 0.2, (
        f"{peak - small_peak:,} bytes above {input_bytes:,}: {share:.2f}"
    )

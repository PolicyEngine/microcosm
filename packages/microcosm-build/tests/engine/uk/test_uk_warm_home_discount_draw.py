"""policyengine-uk reads the Warm Home Discount draw frs_household_draws stores (microcosm#1815).

The stage's rule is tested engine-free in
tests/engine_free/uk/test_uk_frs_stochastic.py. Here, on the locked engine:
the engine returns the stored draw at the dataset's year and at projected
years, and the receipt follows it; without the column the engine hashes the
household id it holds; and on two geographic clones, which the batched pass
hands the engine one clone at a time, the engine returns each clone's own
stored draw. That the engine's own hash gives a household's clones one draw
where the adapter ranks each batch's ids is held with colliding ids in
packages/microcosm-frame/tests/engine/uk/test_policyengine_uk_identifiers.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.frs_household_draws import (
    WARM_HOME_DISCOUNT_DRAW_COLUMN,
    add_frs_household_draws,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract
from microcosm.frame import WeightKind
from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine
from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

_COUNT = 12
_RECEIPT = "would_receive_warm_home_discount"


def _frame() -> object:
    """Twelve invented single renters, none on Pension Credit."""

    ids = np.arange(1, _COUNT + 1)
    person = pd.DataFrame(
        {
            "person_id": ids * 1000 + 1,
            "person_benunit_id": ids * 100 + 1,
            "person_household_id": ids,
            "age": [40] * _COUNT,
            "is_benunit_head": [True] * _COUNT,
            "is_household_head": [True] * _COUNT,
            # An input the spine stores from its root stage, which the
            # batched engine pass requires as a stored column.
            "months_since_last_birthday": [0.0] * _COUNT,
        }
    )
    benunit = pd.DataFrame({"benunit_id": ids * 100 + 1})
    household = pd.DataFrame(
        {
            "household_id": ids,
            "region": ["WALES"] * _COUNT,
            "household_source_id": ids,
            "source_household_id": ids,
            "household_is_spi_synthetic": [False] * _COUNT,
            # The engine adapter's dataset reads these on every household.
            "council_tax": [0.0] * _COUNT,
            "tenure_type": ["RENT_PRIVATELY"] * _COUNT,
            "rent": [6_000.0] * _COUNT,
        }
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        household_weights=np.ones(_COUNT),
        weight_kind=WeightKind.IMPORTANCE,
        time_period="2024",
    )


def _stored(frame: object) -> object:
    return add_frs_household_draws(frame, contract=load_uk_take_up_contract())


def _read(engine, frame, name: str, year: int) -> np.ndarray:
    return np.asarray(
        engine.materialize(frame, [name], year, dataset_period=2024)[name]
    )


def test_the_engine_reads_the_stored_draw_and_the_receipt_follows_it() -> None:
    engine = PolicyEngineUKEngine()
    frame = _frame()
    stored = _stored(frame)
    draw = stored.table("household")[WARM_HOME_DISCOUNT_DRAW_COLUMN].to_numpy()
    as_engine = draw.astype(np.float32)
    assert len(set(draw.tolist())) == _COUNT

    for year in (2024, 2025, 2029):
        np.testing.assert_array_equal(
            _read(engine, stored, WARM_HOME_DISCOUNT_DRAW_COLUMN, year).astype(
                np.float32
            ),
            as_engine,
        )
    # Without the column the engine hashes the household id it is given.
    own = _read(engine, frame, WARM_HOME_DISCOUNT_DRAW_COLUMN, 2025)
    assert not np.array_equal(own.astype(np.float32), as_engine)

    # No household here receives Pension Credit, so each takes the other
    # qualifying benefits' receipt rate.
    parameters = engine._tax_benefit_system().parameters
    rate = float(
        parameters.gov.ofgem.warm_home_discount.receipt_rate.other_benefits(2025)
    )
    assert 0.0 < rate < 1.0
    receipt = _read(engine, stored, _RECEIPT, 2025).astype(bool)
    assert receipt.tolist() == (as_engine < np.float32(rate)).tolist()


def test_each_geographic_clone_reads_its_own_stored_draw() -> None:
    clones = clone_first_frame(_frame(), 2)
    household = clones.table("household")
    index = household["household_clone_index"].to_numpy()
    assert (
        household.loc[index == 0, "source_household_id"].tolist()
        == household.loc[index == 1, "source_household_id"].tolist()
    )
    engine = PolicyEngineUKEngine(clones=2)

    stored = _stored(clones)
    draw = stored.table("household")[WARM_HOME_DISCOUNT_DRAW_COLUMN].to_numpy()
    read = _read(engine, stored, WARM_HOME_DISCOUNT_DRAW_COLUMN, 2025)
    np.testing.assert_array_equal(read.astype(np.float32), draw.astype(np.float32))
    assert (draw[index == 0] != draw[index == 1]).all()
    # Geographic clone 0 keeps the one-clone frame's ids, so its draw too.
    one = _stored(_frame()).table("household")[WARM_HOME_DISCOUNT_DRAW_COLUMN]
    np.testing.assert_array_equal(draw[index == 0], one.to_numpy())

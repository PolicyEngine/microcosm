"""Property tests: location clones never move a tail survival verdict.

A location clone is one more copy of its tail tax unit: it carries its donor
and recipient, and a ``1 / K`` share of its weight. The check must accept a
selection that keeps every copy and name each copy a selection drops.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from microcosm.build.us_runtime.puf_capital_gains_tail import (
    PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN,
    PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN,
    assert_puf_capital_gains_tail_survives_selection,
)
from test_support.microcosm_build.us_puf_capital_gains_tail import (
    household_person_mask,
    located_frame,
    synthetic_tail_frame,
    tail_weight_by_donor,
)

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
settings = hypothesis.settings
HealthCheck = hypothesis.HealthCheck


@st.composite
def _tail_scenarios(draw) -> dict:
    counts = draw(st.lists(st.integers(1, 3), min_size=1, max_size=5))
    total = sum(counts)
    return {
        "household_weights": draw(
            st.lists(
                st.floats(0.01, 1e6, allow_nan=False, allow_infinity=False),
                min_size=len(counts),
                max_size=len(counts),
            )
        ),
        "tax_units_per_household": counts,
        "applied": draw(st.lists(st.booleans(), min_size=total, max_size=total)),
        "donor_ids": draw(
            st.lists(
                st.integers(0, 2**40),
                min_size=total,
                max_size=total,
                unique=True,
            )
        ),
    }


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(scenario=_tail_scenarios(), clones=st.integers(1, 4), data=st.data())
def test_tail_survival_property_over_location_clones(
    scenario: dict,
    clones: int,
    data,
) -> None:
    frame = synthetic_tail_frame(**scenario)
    reference = assert_puf_capital_gains_tail_survives_selection(frame, frame)
    located = located_frame(frame, clones)

    # Every tail decision is made once per source tax unit and fanned out.
    for column in (
        PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN,
        PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN,
    ):
        assert np.array_equal(
            located.table("tax_unit")[column].to_numpy(),
            np.repeat(frame.table("tax_unit")[column].to_numpy(), clones),
        )
    full = assert_puf_capital_gains_tail_survives_selection(located, located)
    assert full["passed"]
    assert full["donor_source_ids_sha256"] == reference["donor_source_ids_sha256"]
    assert full["base_tail_record_count"] == (
        clones * reference["base_tail_record_count"]
    )
    assert math.isclose(
        full["tail_design_weight"],
        reference["tail_design_weight"],
        rel_tol=1e-12,
        abs_tol=0.0,
    )
    assert ("tail_donor_count" in full) == (clones > 1)
    # Per-donor weight is conserved across that donor's location copies.
    located_by_donor = tail_weight_by_donor(located)
    reference_by_donor = tail_weight_by_donor(frame)
    assert located_by_donor.index.tolist() == reference_by_donor.index.tolist()
    np.testing.assert_allclose(
        located_by_donor.to_numpy(),
        reference_by_donor.to_numpy(),
        rtol=1e-12,
        atol=0.0,
    )

    household_count = len(located.table("household"))
    keep = np.asarray(
        data.draw(
            st.lists(
                st.booleans(),
                min_size=household_count,
                max_size=household_count,
            ).filter(any)
        ),
        dtype=bool,
    )
    selected = located.select(household_person_mask(located, keep))
    tax_unit = located.table("tax_unit")
    applied_units = tax_unit.loc[
        tax_unit[PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN].astype(bool), "tax_unit_id"
    ]
    dropped = int(
        (~applied_units.isin(selected.table("tax_unit")["tax_unit_id"])).sum()
    )
    if dropped == 0:
        assert (
            assert_puf_capital_gains_tail_survives_selection(located, selected) == full
        )
    else:
        noun = "donor location copy(ies)" if clones > 1 else "donor(s)"
        with pytest.raises(
            ValueError,
            match=re.escape(f"missing {dropped} {noun}, extra 0 {noun}."),
        ):
            assert_puf_capital_gains_tail_survives_selection(located, selected)

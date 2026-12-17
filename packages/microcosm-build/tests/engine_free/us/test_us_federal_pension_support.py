"""Federal pension shares survive tax-detail imputation (#2173)."""

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.puf_support import (
    PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    PUF_ABSENT_CELLS_PRESERVE_NULLS,
    PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS,
    PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS,
    PUF_TAX_DETAIL_PERSON_LEAVES,
    clone_us_frame_for_puf_support,
    finalize_us_puf_tax_detail_predictions,
)
from microcosm.build.us_runtime.support_provenance import puf_tax_detail_clone_mask
from microcosm.frame import Frame
from test_support.microcosm_build.us_puf_support import (
    _minimal_us_frame,
    _puf_recipient_frame,
)

PRIVATE = "taxable_private_pension_income"
PUBLIC = "taxable_public_pension_income"
FEDERAL = "taxable_federal_pension_income"


def _finalize(
    base: Frame, totals: list[float], *, policy: str = PUF_ABSENT_CELLS_LEGACY_ZERO_FILL
) -> pd.DataFrame:
    frame = clone_us_frame_for_puf_support(base)
    units = frame.table("tax_unit")
    predictions = pd.DataFrame(
        {PRIVATE: totals, PUBLIC: 0.0},
        index=units.index[puf_tax_detail_clone_mask(units, entity="tax_unit")],
    )
    result = finalize_us_puf_tax_detail_predictions(
        frame,
        predictions.assign(weight=1.0),
        predictions,
        person_outputs=(PRIVATE, PUBLIC),
        tax_unit_outputs=(),
        recipient_share_bound_outputs=(),
        absent_cells=policy,
    )
    person = result.table("person")
    detail = puf_tax_detail_clone_mask(person, entity="person")
    for column in (PRIVATE, PUBLIC, FEDERAL):
        np.testing.assert_array_equal(
            person.loc[~detail, column], base.table("person")[column]
        )
    return person.loc[detail]


def test_fraction_follows_each_person_after_public_allocation() -> None:
    assert FEDERAL in PUF_TAX_DETAIL_PERSON_LEAVES
    assert FEDERAL not in PUF_TAX_DETAIL_DEFAULT_PERSON_OUTPUTS
    assert PUF_TAX_DETAIL_PENSION_COMPONENT_OUTPUTS == (PRIVATE, PUBLIC)
    base = _minimal_us_frame()
    person = base.table("person")
    # The joint unit's two public pensions are 25% and 75% federal.
    person[PUBLIC] = [100.0, 300.0, 0.0]
    person[PRIVATE] = [0.0, 400.0, 0.0]
    person[FEDERAL] = [25.0, 225.0, 0.0]
    result = _finalize(base, [2400.0, 800.0], policy=PUF_ABSENT_CELLS_PRESERVE_NULLS)

    # The original half-public split still allocates 1:3 to joint recipients.
    np.testing.assert_array_equal(result[PRIVATE], [0.0, 1200.0, 400.0])
    np.testing.assert_array_equal(result[PUBLIC], [300.0, 900.0, 400.0])
    np.testing.assert_array_equal(result[FEDERAL], [75.0, 675.0, 250.0])


def test_fallback_uses_weighted_public_dollars() -> None:
    # The first two people account for all the observed public dollars.
    # Tripling the first one's weight raises the federal share from 1/4 to 1/2.
    for weight, expected in ((1.0, 200.0), (3.0, 400.0)):
        base = _puf_recipient_frame([0.0] * 3, [0.0] * 3, [weight, 1.0, 1.0])
        person = base.table("person")
        person[PRIVATE] = 0.0
        person[PUBLIC] = [100.0, 300.0, 0.0]
        person[FEDERAL] = [100.0, 0.0, 0.0]
        result = _finalize(base, [1000.0, 1200.0, 800.0])
        np.testing.assert_array_equal(result[PUBLIC], [1000.0, 1200.0, 800.0])
        np.testing.assert_array_equal(result[FEDERAL], [1000.0, 0.0, expected])


def test_no_public_basis_gives_zero_federal_even_after_imputation() -> None:
    base = _minimal_us_frame()
    base.table("person")[[PRIVATE, PUBLIC, FEDERAL]] = 0.0
    result = _finalize(base, [100.0, 200.0])
    np.testing.assert_array_equal(result[PUBLIC], [50.0, 0.0, 100.0])
    np.testing.assert_array_equal(result[FEDERAL], [0.0, 0.0, 0.0])


def test_invalid_federal_basis_raises_before_rescaling() -> None:
    base = _minimal_us_frame()
    person = base.table("person")
    person[PRIVATE] = 0.0
    person[PUBLIC] = [100.0, 0.0, 0.0]
    for invalid in (-1.0, 101.0, np.inf, np.nan):
        person[FEDERAL] = [invalid, 0.0, 0.0]
        with pytest.raises(ValueError, match="(?i)federal"):
            _finalize(base, [0.0, 0.0])

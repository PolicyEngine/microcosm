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
from microcosm.build.us_runtime.support_provenance import (
    puf_tax_detail_clone_mask,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.frame import Frame
from test_support.microcosm_build.us_puf_support import (
    _minimal_us_frame,
    _puf_recipient_frame,
)

PRIVATE = "taxable_private_pension_income"
PUBLIC = "taxable_public_pension_income"
FEDERAL = "taxable_federal_pension_income"


def _finalize(
    base: Frame,
    totals: list[float],
    *,
    policy: str = PUF_ABSENT_CELLS_LEGACY_ZERO_FILL,
    frame: Frame | None = None,
    level_pin: bool = False,
) -> pd.DataFrame:
    if frame is None:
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
        # Tests of the split narrow the donor-level pin away; level_pin keeps it.
        donor_level_pin_outputs=None if level_pin else (),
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
    # The joint unit's two public pensions are 25% and 75% federal.
    base = _minimal_us_frame().with_columns(
        "person",
        **{
            PUBLIC: [100.0, 300.0, 0.0],
            PRIVATE: [0.0, 400.0, 0.0],
            FEDERAL: [25.0, 225.0, 0.0],
        },
    )
    result = _finalize(base, [2400.0, 800.0], policy=PUF_ABSENT_CELLS_PRESERVE_NULLS)

    # The original half-public split still allocates 1:3 to joint recipients.
    np.testing.assert_array_equal(result[PRIVATE], [0.0, 1200.0, 400.0])
    np.testing.assert_array_equal(result[PUBLIC], [300.0, 900.0, 400.0])
    np.testing.assert_array_equal(result[FEDERAL], [75.0, 675.0, 250.0])


def test_federal_share_follows_the_public_amount_after_the_level_pin() -> None:
    base = _minimal_us_frame().with_columns(
        "person",
        **{
            PUBLIC: [100.0, 300.0, 0.0],
            PRIVATE: [0.0, 400.0, 0.0],
            FEDERAL: [25.0, 225.0, 0.0],
        },
    )
    result = _finalize(
        base,
        [2400.0, 800.0],
        policy=PUF_ABSENT_CELLS_PRESERVE_NULLS,
        level_pin=True,
    )

    public = result[PUBLIC].to_numpy(dtype=np.float64)
    # The pin moves the pension leaves away from the unpinned allocation.
    assert not np.allclose(public, [300.0, 900.0, 400.0])
    # Each share is unchanged: 25%, 75%, and the weighted 250/400 fallback.
    np.testing.assert_allclose(result[FEDERAL], public * [0.25, 0.75, 0.625])
    assert (result[FEDERAL].to_numpy(dtype=np.float64) <= public).all()


def test_mixed_clone_indices_preserve_distinct_federal_shares() -> None:
    base = _puf_recipient_frame([0.0] * 2, [0.0] * 2, [1.0, 1.0]).with_columns(
        "person",
        **{PRIVATE: [0.0, 300.0], PUBLIC: [100.0, 300.0], FEDERAL: [25.0, 225.0]},
    )
    frame = clone_us_frame_for_puf_support(base).with_columns(
        "person", **{support_clone_index_column("person"): [0, 0, 1, "1"]}
    )

    result = _finalize(base, [400.0, 800.0], frame=frame)

    # Filers are read by tax unit and role, so the text index changes nothing:
    # each unit splits by its own pensions, all public and half public.
    np.testing.assert_array_equal(result[PRIVATE], [0.0, 400.0])
    np.testing.assert_array_equal(result[PUBLIC], [400.0, 400.0])
    np.testing.assert_array_equal(result[FEDERAL], [100.0, 300.0])


def test_string_clone_indices_include_weighted_federal_fallback() -> None:
    base = _puf_recipient_frame([0.0] * 3, [0.0] * 3, [3.0, 1.0, 1.0]).with_columns(
        "person",
        **{PRIVATE: 0.0, PUBLIC: [100.0, 300.0, 0.0], FEDERAL: [100.0, 0.0, 0.0]},
    )
    frame = clone_us_frame_for_puf_support(base)
    index = support_clone_index_column("person")
    frame = frame.with_columns(
        "person", **{index: frame.table("person")[index].astype(str)}
    )

    result = _finalize(base, [400.0, 800.0, 600.0], frame=frame)

    # Every reported pension is public, so the third unit's is too. Its federal
    # share is (3 * 100) / (3 * 100 + 300) of the allocated public dollars.
    np.testing.assert_array_equal(result[PRIVATE], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(result[PUBLIC], [400.0, 800.0, 600.0])
    np.testing.assert_array_equal(result[FEDERAL], [400.0, 0.0, 300.0])


def test_federal_shares_follow_reversed_joint_detail_rows() -> None:
    base = _minimal_us_frame().with_columns(
        "person",
        **{
            PRIVATE: [0.0, 400.0, 0.0],
            PUBLIC: [100.0, 300.0, 0.0],
            FEDERAL: [25.0, 225.0, 0.0],
        },
    )
    frame = clone_us_frame_for_puf_support(base)
    reordered = frame.table("person").iloc[[0, 1, 2, 4, 3, 5]].reset_index(drop=True)
    frame = frame.replace_tables(person=reordered)

    result = _finalize(base, [2400.0, 800.0], frame=frame)

    source_id = support_source_id_column("person")
    assert result[source_id].tolist() == [2, 1, 3]
    assert result.set_index(source_id)[FEDERAL].to_dict() == {
        1: 75.0,
        2: 675.0,
        3: 250.0,
    }


def test_fallback_uses_weighted_public_dollars() -> None:
    # The first two people account for all the observed public dollars.
    # Tripling the first one's weight raises the federal share from 1/4 to 1/2.
    for weight, expected in ((1.0, 200.0), (3.0, 400.0)):
        base = _puf_recipient_frame(
            [0.0] * 3, [0.0] * 3, [weight, 1.0, 1.0]
        ).with_columns(
            "person",
            **{PRIVATE: 0.0, PUBLIC: [100.0, 300.0, 0.0], FEDERAL: [100.0, 0.0, 0.0]},
        )
        result = _finalize(base, [1000.0, 1200.0, 800.0])
        np.testing.assert_array_equal(result[PUBLIC], [1000.0, 1200.0, 800.0])
        np.testing.assert_array_equal(result[FEDERAL], [1000.0, 0.0, expected])


def test_no_public_basis_gives_zero_federal_even_after_imputation() -> None:
    base = _minimal_us_frame().with_columns(
        "person", **{PRIVATE: 0.0, PUBLIC: 0.0, FEDERAL: 0.0}
    )
    result = _finalize(base, [100.0, 200.0])
    np.testing.assert_array_equal(result[PUBLIC], [50.0, 0.0, 100.0])
    np.testing.assert_array_equal(result[FEDERAL], [0.0, 0.0, 0.0])


def test_invalid_federal_basis_raises_before_rescaling() -> None:
    base = _minimal_us_frame().with_columns(
        "person", **{PRIVATE: 0.0, PUBLIC: [100.0, 0.0, 0.0]}
    )
    for invalid in (-1.0, 101.0, np.inf, np.nan):
        invalid_base = base.with_columns("person", **{FEDERAL: [invalid, 0.0, 0.0]})
        with pytest.raises(ValueError, match="(?i)federal"):
            _finalize(invalid_base, [0.0, 0.0])

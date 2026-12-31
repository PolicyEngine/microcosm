"""JCT reform branches against policyengine-us: the reforms of part 3.

``test_jct_reform_batches_match_the_reform_argument_construction`` runs once
per shipped JCT reform. ``JCT_REFORM_PARTS`` spreads the reforms over
``test_us_jct_reform_batches_part_1.py`` to ``_part_3.py``, so the US engine
job can run them side by side; ``test_us_jct_reform_batches.py`` checks that
the parts hold each reform once.
"""

from __future__ import annotations

import pytest

from test_support.microcosm_build.us_jct_reform_batches import (
    JCT_REFORM_PARTS,
    JctBaseline,
    assert_reform_batches_match_the_reform_argument_construction,
    jct_baseline,
)

PART = 3


@pytest.fixture(scope="module")
def baseline() -> JctBaseline:
    return jct_baseline()


@pytest.mark.parametrize("reform_index", JCT_REFORM_PARTS[PART - 1])
def test_jct_reform_batches_match_the_reform_argument_construction(
    baseline: JctBaseline, reform_index: int
) -> None:
    """Each shipped JCT reform of this part scores the same household income
    tax, byte for byte, in branches of two batches' current-law simulations
    made after their base passes as on batch simulations given the reform that
    replaces the variable's formula with zero, as ``reform=`` as well as
    through their system. Each reform changes income tax for at least one
    fixture household and passes the refusals of a branch, and each batch's
    base columns read the same after its branches."""

    assert_reform_batches_match_the_reform_argument_construction(baseline, reform_index)

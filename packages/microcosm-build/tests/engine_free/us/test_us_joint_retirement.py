"""Properties of whole-vector retirement participation hot-deck draws."""

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime.joint_retirement import (
    RETIREMENT_COLUMNS,
    draw_joint_retirement_vectors,
)


def _donors():
    vectors = np.array(
        [
            [0, 0, 10, 20, 0],  # IRA only
            [40, 10, 0, 0, 0],  # Employer only
            [20, 5, 10, 10, 0],  # Both
            [0, 0, 20, 0, 10],  # IRA + SE pension
        ],
        dtype=float,
    )
    donor = pd.DataFrame(vectors, columns=RETIREMENT_COLUMNS)
    return donor.assign(
        donor_id=np.arange(4),
        age=45,
        has_wages=True,
        has_self_employment=True,
        rank_value=1,
        weight=[1.0, 2.0, 3.0, 4.0],
    )


def _recipients(n=1000):
    return pd.DataFrame(
        {
            "person_id": np.arange(n),
            "age": 45,
            "has_wages": True,
            "has_self_employment": True,
            "rank_value": 1,
            "weight": 1.0,
        }
    )


def _draw(donor, recipient, seed=0):
    return draw_joint_retirement_vectors(
        donor,
        recipient,
        donor_weight="weight",
        recipient_weight="weight",
        seed=seed,
        age_breaks=[35, 50, 65],
    )


@pytest.mark.parametrize("seed", range(10))
def test_nonnegative_complete_tuples_preserve_joint_shares_and_amounts(seed):
    donor = _donors()
    result = _draw(donor, _recipients(), seed)
    assert np.isfinite(result.to_numpy()).all()
    assert (result.to_numpy() >= 0).all()
    source_tuples = set(map(tuple, donor[list(RETIREMENT_COLUMNS)].to_numpy()))
    assert set(map(tuple, result.to_numpy())) == source_tuples
    ira = result[list(RETIREMENT_COLUMNS[2:4])].sum(axis=1) > 0
    employer = result[list(RETIREMENT_COLUMNS[:2])].sum(axis=1) > 0
    assert (ira & ~employer).mean() == 0.5
    assert (~ira & employer).mean() == 0.2
    assert (ira & employer).mean() == 0.3
    expected = np.average(donor[list(RETIREMENT_COLUMNS)], axis=0, weights=donor.weight)
    np.testing.assert_allclose(result.mean(), expected, rtol=0, atol=1e-12)


def test_row_permutation_preserves_identity_keyed_draws():
    donor, recipient = _donors(), _recipients()
    original = _draw(donor, recipient, 4)
    shuffled = _draw(
        donor.sample(frac=1, random_state=1),
        recipient.sample(frac=1, random_state=2),
        4,
    )
    pd.testing.assert_frame_equal(original, shuffled.reindex(original.index))
    assert not original.equals(_draw(donor, recipient, 5))


def test_income_constraints_select_compatible_tuple_without_erasing_legs():
    recipient = _recipients(20)
    recipient["has_wages"] = False
    recipient["has_self_employment"] = False
    result = _draw(_donors(), recipient)
    np.testing.assert_allclose(result.to_numpy(), np.tile([0, 0, 10, 20, 0], (20, 1)))


def test_zero_weight_and_zero_total_donors_never_enter_a_pool():
    donor = _donors()
    donor.loc[0, "weight"] = 0
    donor.loc[1, list(RETIREMENT_COLUMNS)] = 0
    result = _draw(donor, _recipients(7))
    assert result.attrs["joint_retirement"]["cells"][0]["donor_rows"] == 2
    assert set(map(tuple, result.to_numpy())) == set(
        map(tuple, donor.loc[2:, list(RETIREMENT_COLUMNS)].to_numpy())
    )
    with pytest.raises(SourceRuntimeError, match="positive-weight donors"):
        _draw(donor.iloc[:2], _recipients(1))


@pytest.mark.parametrize(
    "position, wages, self_employed", [(1, False, True), (3, True, False)]
)
def test_incompatible_pool_refuses_instead_of_dropping_a_component(
    position, wages, self_employed
):
    recipient = _recipients(1).assign(
        has_wages=wages, has_self_employment=self_employed
    )
    with pytest.raises(SourceRuntimeError, match="No compatible"):
        _draw(_donors().iloc[[position]], recipient)


def test_widen_age_before_relaxing_earnings_and_keep_age_when_possible():
    donors = _donors().assign(
        age=[25, 45, 55, 65], has_self_employment=[False, True, True, True]
    )
    recipient = _recipients(2).assign(age=[45, 55], has_self_employment=[False, True])
    drawn = _draw(donors, recipient)
    np.testing.assert_array_equal(
        drawn.to_numpy(), donors.loc[[0, 2], list(RETIREMENT_COLUMNS)].to_numpy()
    )
    assert drawn.attrs["joint_retirement"]["fallback_cells"] == 1


def test_weighted_midpoints_match_total_rank_in_both_tables():
    donors = _donors().iloc[:2].assign(rank_value=[30, 50], weight=[3, 1])
    recipient = _recipients(3).assign(rank_value=[200, 100, 300], weight=[2, 7, 1])
    drawn = _draw(donors, recipient)
    np.testing.assert_array_equal(
        drawn.to_numpy(), donors.loc[[1, 0, 1], list(RETIREMENT_COLUMNS)].to_numpy()
    )


@pytest.mark.parametrize("column", ["donor_id", "person_id"])
def test_tie_breaking_requires_unique_identities(column):
    donors, recipients = _donors(), _recipients(3)
    table = donors if column == "donor_id" else recipients
    table.loc[1, column] = table.loc[0, column]
    with pytest.raises(SourceRuntimeError, match="unique"):
        _draw(donors, recipients)


@pytest.mark.parametrize(
    "column,value",
    [("weight", -1), (RETIREMENT_COLUMNS[0], np.nan), (RETIREMENT_COLUMNS[1], -1)],
)
def test_invalid_source_fails_closed(column, value):
    donor = _donors()
    donor.loc[0, column] = value
    with pytest.raises(SourceRuntimeError, match="nonfinite|nonnegative"):
        _draw(donor, _recipients())


def test_only_the_active_protocol_adds_a_survey_draw_and_keeps_the_training_cap():
    from microcosm.build.spec_engine.seeds import (
        LEGACY_V1_1_PROTOCOL,
        LEGACY_V1_PROTOCOL,
    )

    name = "retirement_contributions_cps_joint_draw"
    assert name not in {site.id for site in LEGACY_V1_PROTOCOL.sites}
    site = LEGACY_V1_1_PROTOCOL.site(name)
    assert site.value_source == "run_request.build_model_seed"
    assert (
        site.stream
        == LEGACY_V1_1_PROTOCOL.site("retirement_contributions_training_cap").stream
    )
    (kernel,) = [k for k in LEGACY_V1_1_PROTOCOL.kernels if k.id == site.kernel]
    assert {
        "microcosm.build.us_runtime.joint_retirement",
        "microcosm.build.us_runtime.scf_retirement",
    } <= set(kernel.source_modules)
    assert len(LEGACY_V1_1_PROTOCOL.sites) == 84
    assert len(LEGACY_V1_PROTOCOL.sites) == 53

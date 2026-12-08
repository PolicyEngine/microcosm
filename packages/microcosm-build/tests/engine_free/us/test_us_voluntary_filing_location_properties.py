"""Property tests: location clones never move a voluntary-filing decision.

A location clone differs from its source copy only in location, so it is one
more copy of its source unit: the canonical predictor row, and so every
positional QRF draw, is the ``K = 1`` one, and the one source decision fans
out to every support and location copy while weight splits ``w / K``.
"""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_voluntary_filing import *

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
settings = hypothesis.settings
HealthCheck = hypothesis.HealthCheck

_PROPERTY = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@st.composite
def _scenarios(draw) -> Frame:
    """Small historical support frames with random wages, tails and survivors."""

    n_households = draw(st.integers(3, 7))
    households = st.integers(1, n_households)
    return _location_scenario_frame(
        n_households,
        wages=draw(st.lists(st.integers(0, 25), min_size=1, max_size=12)),
        tail_households=draw(st.sets(households, max_size=3)),
        drop_native=draw(st.sets(households, max_size=n_households)),
        drop_primary=draw(st.sets(households, max_size=2)),
    )


@_PROPERTY
@given(frame=_scenarios(), clones=st.integers(1, 4))
def test_location_clones_fan_out_the_k1_source_decisions(
    frame: Frame, clones: int
) -> None:
    expected = _impute_with_fake_qrf(frame)
    (expected_receiver,) = _PositionalQRF.receivers
    cloned = clone_frame_for_location(frame, clones)

    # No refusal, and the receiver is exactly the K = 1 receiver.
    predicted = _impute_with_fake_qrf(cloned)
    (receiver,) = _PositionalQRF.receivers
    pd.testing.assert_frame_equal(receiver, expected_receiver)
    assert len(receiver) == frame.table("tax_unit")["tax_unit_source_id"].nunique()

    # Fan-out commutes with location cloning; every copy of a source agrees
    # and carries the K = 1 decision.
    np.testing.assert_array_equal(
        predicted.to_numpy(), np.repeat(expected.to_numpy(), clones)
    )
    pd.testing.assert_series_equal(
        _source_decisions(cloned, predicted), _source_decisions(frame, expected)
    )

    # Per-source weight and weighted true/false totals are conserved; counts,
    # flags and gate failures are unchanged.
    summary = _assert_location_summary_matches_k1(frame, expected, clones)
    assert summary["clone_mismatch_source_units"] == 0
    assert summary["clone_metadata_missing"] is False

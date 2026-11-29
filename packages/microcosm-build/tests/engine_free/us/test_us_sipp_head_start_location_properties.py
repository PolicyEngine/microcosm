"""Property tests: SIPP Head Start decisions commute with location cloning.

A location clone (``block_location.clone_frame_for_location``) is a distinct
copy of its source unit that differs only in location. For every small
historical PUF-support population (native, PUF-detail and capital-gains tail
copies) and every K in 1..4:

1. No refusal: (source ID, support copy rank, location clone index) is unique.
2. One decision per source person, shared by every support and location copy.
3. Fan-out commutes with location cloning: the canonical predictor rows are
   unchanged and ``impute(clone(F, K)) == repeat(impute(F), K)`` under a fake
   QRF that, like the real one, draws once per canonical row in row order.
4. Location clone 0 is canonical: changing the other clones' predictors does
   not move the output.
5. Weight: every copy carries ``w / K``, so each source person's weight and
   the eligible weighted take-up share are conserved.

Hypothesis is a workspace dev dependency; the clean-wheel lane installs only
pytest, where these property tests skip.
"""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_sipp_head_start import *

from microcosm.build.us_runtime.support_provenance import location_clone_index_series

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

_MEMBER = st.tuples(
    st.one_of(st.integers(0, 12), st.integers(18, 70)),
    st.booleans(),
    st.sampled_from([0.0, 4_000.0, 25_000.0, 61_000.0]),
)


@st.composite
def _scenarios(draw):
    households = draw(
        st.lists(st.lists(_MEMBER, min_size=1, max_size=4), min_size=1, max_size=5)
    )
    count = len(households)
    tails = draw(st.lists(st.integers(1, count), unique=True, max_size=count))
    weights = draw(
        st.lists(
            st.floats(0.25, 400.0, allow_nan=False, allow_infinity=False),
            min_size=count,
            max_size=count,
        )
    )
    clones = draw(st.integers(1, 4))
    seed = draw(st.integers(0, 2**16))
    return households, sorted(tails), weights, clones, seed


def _impute_recording_receiver(
    frame: Frame, seed: int
) -> tuple[pd.Series, pd.DataFrame | None]:
    _FakeQRF.instances.clear()
    predicted = impute_us_sipp_head_start(frame, _donor(), seed=seed)
    return predicted, _FakeQRF.instances[-1].receiver


def _weight_by_source(frame: Frame) -> pd.Series:
    person = frame.table("person")
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    return (
        pd.Series(weights, index=person["person_source_id"].to_numpy())
        .groupby(level=0)
        .sum()
    )


def _summary(frame: Frame, predicted: pd.Series) -> dict[str, object]:
    person = frame.table("person").copy()
    person[_OUTPUT] = predicted.to_numpy(dtype=bool)
    return us_sipp_head_start_summary(_replace_person(frame, person))


@_PROPERTY
@given(scenario=_scenarios())
def test_head_start_decisions_commute_with_location_cloning(scenario) -> None:
    households, tails, weights, clones, seed = scenario
    frame = _support_population_frame(
        households, tails=tails, household_weights=weights
    )
    located = _located(frame, clones)
    person = located.table("person")
    location = location_clone_index_series(person, entity="person")
    # Location clone 0 must be the canonical row: flip every other clone's
    # sex so a non-zero clone winning would change the fake QRF's draw.
    perturbed_person = person.copy()
    others = location.ne(0).to_numpy()
    perturbed_person.loc[others, "is_female"] = ~perturbed_person.loc[
        others, "is_female"
    ].astype(bool)
    perturbed = _replace_person(located, perturbed_person)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "QRF", _DrawOrderQRF)
        base, base_receiver = _impute_recording_receiver(frame, seed)
        predicted, receiver = _impute_recording_receiver(located, seed)
        from_clone_zero, perturbed_receiver = _impute_recording_receiver(
            perturbed, seed
        )

    # (1) Every copy is distinct under the three-part copy key.
    copy_key = pd.DataFrame(
        {
            "source": person["person_source_id"].to_numpy(),
            "rank": person["person_support_clone_index"].to_numpy(),
            "location": location.to_numpy(),
        }
    )
    assert not copy_key.duplicated().any()

    # (3) The canonical rows and the draw stream do not see K.
    canonical, source_key, eligible = module._recipient_predictors(frame)
    located_canonical, located_key, located_eligible = module._recipient_predictors(
        located
    )
    pd.testing.assert_frame_equal(located_canonical, canonical)
    np.testing.assert_array_equal(located_eligible, eligible)
    np.testing.assert_array_equal(
        located_key.to_numpy(), np.repeat(source_key.to_numpy(), clones)
    )
    if base_receiver is None:
        assert receiver is None and perturbed_receiver is None
    else:
        pd.testing.assert_frame_equal(receiver, base_receiver)
        pd.testing.assert_frame_equal(perturbed_receiver, base_receiver)
    expected = np.repeat(base.to_numpy(), clones)
    np.testing.assert_array_equal(predicted.to_numpy(), expected)
    # (4) Location clone 0 decides, whatever the other clones carry.
    np.testing.assert_array_equal(from_clone_zero.to_numpy(), expected)

    # (2) One decision per source person across every copy.
    decisions = pd.DataFrame(
        {"source": person["person_source_id"].to_numpy(), "value": predicted}
    )
    assert (decisions.groupby("source")["value"].nunique() == 1).all()

    # (5) Every copy carries w / K; source-level totals are conserved.
    pd.testing.assert_series_equal(
        _weight_by_source(located),
        _weight_by_source(frame),
        check_exact=False,
        rtol=1e-12,
    )
    base_summary = _summary(frame, base)
    summary = _summary(located, predicted)
    assert summary["clone_mismatch_count"] == 0
    assert summary["eligible_count"] == clones * base_summary["eligible_count"]
    assert summary["eligible_weight"] == pytest.approx(
        base_summary["eligible_weight"], rel=1e-12, abs=1e-12
    )
    assert summary["eligible_weighted_take_up_share"] == pytest.approx(
        base_summary["eligible_weighted_take_up_share"], rel=1e-12, abs=1e-12
    )

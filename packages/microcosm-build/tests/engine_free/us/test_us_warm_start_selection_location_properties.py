"""Properties of frozen-support selection on location-cloned frames.

Over small random bases (several support copies and persons per source
household, varied weights) and ``K`` in ``1..4`` built by the real
``clone_frame_for_location``:

- a selection distilled from any subset of base copies recovers exactly that
  subset, with no refusal;
- naming every location copy of a ``K = 1`` selection fans its decision out:
  every copy of an identity shares the ``K = 1`` decision, the reduced frame
  is the ``K``-cloned ``K = 1`` support, and each identity's mass is
  conserved;
- on ``K > 1`` the ``K = 1`` selection itself is refused, and a repeated
  (identity, support copy, location copy) triple is refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.build.us_runtime.warm_start_selection import (
    DEFAULT_SELECTION_JOIN_KEY,
    load_selection_source_from_h5,
    select_frozen_support,
)
from test_support.microcosm_build.us_warm_start_selection import (
    LOCATED_JOIN_KEY,
    SUPPORT_COPIES,
    all_copies_source,
    frame_from_households,
    frame_values,
    located,
    mass_by_identity,
    select_households,
    with_duplicated_household,
)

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
def _households(draw) -> list[dict[str, object]]:
    """1-5 source households, each with 1-3 support copies and 1-3 persons."""

    n_sources = draw(st.integers(1, 5))
    source_ids = draw(
        st.lists(
            st.integers(1, 9_999), min_size=n_sources, max_size=n_sources, unique=True
        )
    )
    households: list[dict[str, object]] = []
    for source_id in source_ids:
        year = draw(st.sampled_from([2023, 2024]))
        copies = draw(
            st.lists(
                st.sampled_from(SUPPORT_COPIES), min_size=1, max_size=3, unique=True
            )
        )
        for clone, channel in sorted(copies):
            households.append(
                {
                    "source_year": year,
                    "source_household_id": source_id,
                    "clone": clone,
                    "channel": channel,
                    "n_persons": draw(st.integers(1, 3)),
                    "weight": draw(
                        st.floats(0.5, 5_000.0, allow_nan=False, allow_infinity=False)
                    ),
                }
            )
    return households


def _nonempty_mask(data, n: int) -> np.ndarray:
    return np.array(
        data.draw(st.lists(st.booleans(), min_size=n, max_size=n).filter(any))
    )


@_PROPERTY
@given(households=_households(), clones=st.integers(1, 4), data=st.data())
def test__property__any_distilled_subset_of_copies_is_recovered_exactly(
    households, clones: int, data
) -> None:
    base = located(frame_from_households(households), clones)
    keep = _nonempty_mask(data, base.n("household"))
    subset = select_households(base, keep)

    source = load_selection_source_from_h5(subset)
    mask, report = source.base_selection_mask(base)
    reduced, _ = select_frozen_support(base, source)

    expected_key = DEFAULT_SELECTION_JOIN_KEY if clones == 1 else LOCATED_JOIN_KEY
    assert source.join_key == expected_key
    np.testing.assert_array_equal(mask, keep)
    assert report.n_selected == report.n_source == int(keep.sum())
    assert report.n_unmapped == report.n_ambiguous == 0
    assert frame_values(reduced) == frame_values(subset)


@_PROPERTY
@given(households=_households(), clones=st.integers(1, 4), data=st.data())
def test__property__selecting_all_copies_fans_out_the_k1_decision(
    households, clones: int, data
) -> None:
    frame = frame_from_households(households)
    k1_subset = select_households(frame, _nonempty_mask(data, frame.n("household")))
    k1_source = load_selection_source_from_h5(k1_subset)
    k1_mask, _ = k1_source.base_selection_mask(frame)

    base = located(frame, clones)
    source = load_selection_source_from_h5(located(k1_subset, clones))
    mask, _ = source.base_selection_mask(base)
    reduced, _ = select_frozen_support(base, source)

    # One decision per identity, shared by all K location copies.
    np.testing.assert_array_equal(mask, np.repeat(k1_mask, clones))
    per_copy = mask.reshape(-1, clones)
    np.testing.assert_array_equal(per_copy.min(axis=1), per_copy.max(axis=1))
    # Selection commutes with location cloning.
    assert frame_values(reduced) == frame_values(located(k1_subset, clones))
    # Each identity keeps its K=1 mass: K copies of w/K.
    k1_mass = mass_by_identity(k1_subset)
    mass = mass_by_identity(reduced)
    assert mass.keys() == k1_mass.keys()
    for identity, value in k1_mass.items():
        assert mass[identity] == pytest.approx(value, rel=1e-12)
    if clones > 1:
        assert sorted(map(tuple, source.identities)) == sorted(
            map(tuple, all_copies_source(k1_source.identities, clones).identities)
        )
        with pytest.raises(ValueError, match="does not name location copies"):
            k1_source.base_selection_mask(base)


@_PROPERTY
@given(households=_households(), clones=st.integers(1, 4), data=st.data())
def test__property__a_repeated_identity_copy_triple_is_refused(
    households, clones: int, data
) -> None:
    clean = located(frame_from_households(households), clones)
    position = data.draw(st.integers(0, clean.n("household") - 1))
    base = with_duplicated_household(clean, position)
    source = load_selection_source_from_h5(clean)

    with pytest.raises(ValueError, match="not unique in the base frame"):
        source.base_selection_mask(base)
    with pytest.raises(ValueError, match="not unique in the selection source frame"):
        load_selection_source_from_h5(base)

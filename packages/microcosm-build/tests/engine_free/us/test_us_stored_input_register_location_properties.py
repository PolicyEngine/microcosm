"""Properties of the Route A stored-input gate on location-cloned exports.

For any small US frame and any K in 1..4, location cloning
(``block_location.clone_frame_for_location``) refuses nothing the K = 1
export would not refuse: the gate reads column names only, so its verdict is
one decision per frame, shared by every copy of every source unit. The only
change is that each entity's ``{entity}_location_clone_index`` joins the
registered non-variables when K > 1. Each copy carries ``w / K`` of its
source household's weight, so every source total is conserved.
"""

# ruff: noqa: F403, F405
import pytest

from test_support.microcosm_build.us_stored_input_register import *

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")

_PROPERTY = hypothesis.settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)


@st.composite
def _cases(draw):
    sizes = draw(st.lists(st.integers(1, 3), min_size=1, max_size=4))
    weights = draw(
        st.lists(
            st.floats(0.5, 5_000.0, allow_nan=False, allow_infinity=False),
            min_size=len(sizes),
            max_size=len(sizes),
        )
    )
    names = draw(st.sets(st.sampled_from(_PROPERTY_PERSON_COLUMNS)))
    people = sum(sizes)
    person_columns = {
        name: draw(st.lists(st.integers(0, 2), min_size=people, max_size=people))
        for name in sorted(names)
    }
    clones = draw(st.integers(1, 4))
    return sizes, weights, person_columns, clones


def test_property_location_cloning_never_changes_the_gate_verdict(
    builder, monkeypatch
):
    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))

    @_PROPERTY
    @hypothesis.given(_cases())
    def check(case):
        sizes, weights, person_columns, clones = case
        frame = _households_frame(sizes, weights, person_columns)
        cloned = clone_frame_for_location(frame, clones)

        (before,) = _gate_readings(builder, {"k1": frame}).values()
        (after,) = _gate_readings(builder, {"k": cloned}).values()

        # No refusal the K = 1 export would not make, and the same lines.
        assert after["failures"] == before["failures"]
        assert after["details"]["refused"] == before["details"]["refused"]
        expected_refused = sorted(
            {"would_claim_wic", "stale_input"} & set(person_columns)
        )
        assert after["details"]["refused"] == expected_refused
        # Only the location columns join the registered non-variables.
        added = _LOCATION_CLONE_COLUMNS if clones > 1 else frozenset()
        assert after["details"]["registered_non_variables"] == sorted(
            set(before["details"]["registered_non_variables"]) | added
        )
        assert after["stored"] == {
            entity: list(columns)
            for entity, columns in _cloned_stored_tables(
                before["stored"], clones
            ).items()
        }
        if clones == 1:
            assert cloned is frame
            assert after == before

        # Weight: every copy carries w / K; each source total is conserved.
        household = cloned.table("household")
        source = household["household_id"].to_numpy() // clones
        copy_weights = cloned.weights_for("household").values
        source_weights = np.asarray(weights, dtype=np.float64)
        np.testing.assert_allclose(
            copy_weights, np.repeat(source_weights / clones, clones), rtol=0
        )
        totals = np.bincount(source - 1, weights=copy_weights)
        np.testing.assert_allclose(totals, source_weights, rtol=1e-12)
        if clones > 1:
            index = household["household_location_clone_index"].to_numpy()
            np.testing.assert_array_equal(
                index, np.tile(np.arange(clones), len(sizes))
            )

    check()

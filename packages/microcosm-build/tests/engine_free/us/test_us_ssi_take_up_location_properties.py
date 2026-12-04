"""Property: SSI take-up is invariant to location cloning.

``block_location.clone_frame_for_location`` repeats every support row ``K``
times as distinct copies that differ only in location, each carrying
``w / K``. For every small support frame and ``K`` in 1..4, SSI take-up must
accept the cloned frame, keep one decision per source person across every
support and location copy, reproduce the ``K = 1`` decisions row for row,
and conserve each source person's weight. Household weights are multiples of
12, so ``w / K`` is exact and every comparison below is exact.
"""

# ruff: noqa: F403, F405

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
settings = hypothesis.settings
HealthCheck = hypothesis.HealthCheck

from test_support.microcosm_build.us_ssi_take_up import *  # noqa: E402

_PROPERTY = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_CHANNEL_SETS = (("asec", "puf_tax_detail"), ("asec",), ("puf_tax_detail",))
# Multiples of the 12.0 weight unit hit the capacity == target saturation
# boundary exactly; the others land inside and beyond the subsampling range.
_TARGET_VALUES = (6.0, 12.0, 24.0, 60.0, 150.0, 1e6)


@st.composite
def _sources(draw: st.DrawFn) -> list[dict[str, object]]:
    """Source 0 is a dual-channel ASEC reporter, so every frame is valid."""

    sources: list[dict[str, object]] = []
    for number in range(draw(st.integers(min_value=1, max_value=6))):
        channels = (
            _CHANNEL_SETS[0] if number == 0 else draw(st.sampled_from(_CHANNEL_SETS))
        )
        sources.append(
            {
                "band": draw(st.sampled_from(sorted(_AGES))),
                "copies": [
                    (
                        channel,
                        draw(st.booleans()),
                        draw(st.integers(min_value=1, max_value=5)),
                    )
                    for channel in channels
                ],
                "reporter": number == 0 or draw(st.booleans()),
            }
        )
    return sources


_targets = st.fixed_dictionaries(
    {key: st.sampled_from(_TARGET_VALUES) for key in sorted(_AGES)}
)


@_PROPERTY
@given(
    sources=_sources(),
    clone_indexed=st.booleans(),
    clones=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    targets=_targets,
)
def test_ssi_take_up_is_invariant_to_location_cloning(
    sources: list[dict[str, object]],
    clone_indexed: bool,
    clones: int,
    seed: int,
    targets: dict[str, float],
) -> None:
    frame, potential = _synthetic_frame(sources, clone_indexed=clone_indexed)
    base, base_diagnostics = with_us_ssi_take_up(
        frame, uncapped_ssi=potential, seed=seed, targets=targets
    )
    located, located_potential = _located(frame, potential, clones)
    # No refusal: every location copy is a distinct (source, channel,
    # support clone, location clone) identity.
    result, diagnostics = with_us_ssi_take_up(
        located, uncapped_ssi=located_potential, seed=seed, targets=targets
    )

    # One decision per source person, constant across every copy, and equal
    # to the K = 1 decision: row for row, the K = 1 flags repeated.
    pd.testing.assert_series_equal(_source_decisions(result), _source_decisions(base))
    np.testing.assert_array_equal(
        result.table("person")[_OUTPUT].to_numpy(dtype=bool),
        np.repeat(base.table("person")[_OUTPUT].to_numpy(dtype=bool), clones),
    )

    # Per-source weight is conserved exactly.
    pd.testing.assert_series_equal(
        _per_source_person_weight(located),
        _per_source_person_weight(frame),
        check_exact=True,
    )
    _, source = _source_table(located, uncapped_ssi=located_potential, seed=seed)
    _, base_source = _source_table(frame, uncapped_ssi=potential, seed=seed)
    pd.testing.assert_frame_equal(
        source[["candidate_weight", "total_weight", "anchor", "draw"]],
        base_source[["candidate_weight", "total_weight", "anchor", "draw"]],
        check_exact=True,
    )
    np.testing.assert_array_equal(
        source["row_count"], base_source["row_count"] * clones
    )

    # Priors, capacities and every weighted diagnostic are K-invariant.
    assert diagnostics["source_identity_mismatch_count"] == 0
    assert diagnostics["bernoulli_law_violation_count"] == 0
    assert _without_channel_rows(diagnostics) == _without_channel_rows(base_diagnostics)

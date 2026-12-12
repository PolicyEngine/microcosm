"""The SNAP fill propensity's state list from the installed engine (microcosm#1712)."""

from __future__ import annotations

import math

from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SIPP_2023_REFERENCE_DECEMBER,
    snap_bbce_no_asset_test_state_fips,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
)

_CALIFORNIA, _IDAHO, _MICHIGAN = 6, 16, 26


def test_engine_asset_limits_give_the_reference_year_states() -> None:
    builder = _load_builder_module()

    limits = builder._engine_bbce_asset_limits(SIPP_2023_REFERENCE_DECEMBER)
    states = snap_bbce_no_asset_test_state_fips(limits)

    assert math.isinf(limits["CA"]) and limits["CA"] > 0
    assert _CALIFORNIA in states
    # Idaho's BBCE keeps a $5,000 asset test.
    assert _IDAHO not in states
    # Michigan drops its asset test only in 2023, after the 2023 SIPP's
    # reference December, so the measurement leaves it out.
    assert _MICHIGAN not in states
    assert _MICHIGAN in snap_bbce_no_asset_test_state_fips(
        builder._engine_bbce_asset_limits("2023-12-01")
    )

"""The ACS district age bands nest in their states' Census age groups (microcosm#1731).

The ACS local-area release compiles each 119th-Congress district's ACS 2024
1-year age bands (table S0101: eighteen five-year bands, 0 to 4 up to 85 and
over) as shares of its state's Census Vintage 2025 age groups for July 1, 2024
(``target_nesting.nest_district_age_bands``, the declared pass
``pep_state_age_groups_vs_acs_district_age_bands``). The two sets of bands meet
at the intervals whose edges both have: 0 to 4, 5 to 24, the ten-year groups 25
to 74, and 75 and over. For each state and interval, the district bands in it
divide the sum of the state's groups in it, so each band takes the factor of
its state and interval and names the groups in ``cross_grain_parents``. The
compile builds them only with ``district_age_band_targets``, which the local
release sets; the default compile leaves the facts out. The small cases pin
the rule; the pinned feed's surface is checked at the end.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import pandas as pd
import pytest

from microcosm.build.cross_grain import FACTOR_KEY, VALUE_BEFORE_KEY
from microcosm.build.us_runtime import fiscal_targets, target_nesting
from microcosm.build.us_runtime.cross_grain_declarations import (
    DISTRICT_AGE,
    us_bridge_closure_rtol,
)
from microcosm.build.us_runtime.fiscal_targets import (
    US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID,
    US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
    compile_us_fiscal_target_registry,
    is_us_district_age_band_fact,
    is_us_state_age_band_fact,
)
from microcosm.build.us_runtime.target_nesting import PARENTS_KEY, parents_of
from microcosm.calibrate import TargetSpec
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
INF = math.inf
#: The Census Vintage 2025 state age groups: single years to 5, then 6 to 11,
#: 12 to 17, 18 to 24, ten-year groups to 64, 65 to 74, and 75 and over.
GROUPS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 12), (12, 18), (18, 25),
    (25, 35), (35, 45), (45, 55), (55, 65), (65, 75), (75, INF),
)  # fmt: skip
#: The ACS S0101 bands: five-year bands to 84, and 85 and over.
BANDS = (*((lower, lower + 5) for lower in range(0, 85, 5)), (85, INF))
#: Where the two sets meet, and the factor that each interval takes below.
INTERVALS = {
    (0, 5): 1.02,
    (5, 25): 0.98,
    (25, 35): 1.05,
    (35, 45): 0.97,
    (45, 55): 1.0,
    (55, 65): 1.01,
    (65, 75): 0.99,
    (75, INF): 1.04,
}
#: Two districts: the first holds 20 residents for each year of age in its
#: bands, the second 10. The top band counts as five years.
PER_YEAR = {"01": 20.0, "02": 10.0}


def _bound(value: float) -> str:
    return "inf" if value == INF else str(int(value))


def _width(lower: float, upper: float) -> float:
    return (upper if upper != INF else 90) - lower


def _interval_of(lower: float) -> tuple[float, float]:
    return next(
        interval for interval in INTERVALS if interval[0] <= lower < interval[1]
    )


def _spec(name, value, *, level, record_set, state, lower, upper, district=None):
    metadata = {
        "ledger_geography_level": level,
        "ledger_layout_record_set_spec_id": record_set,
        "materializer": "population_age",
        "target_role": "population_age",
        "source_measure_id": "population",
        "state_fips": state,
        "age_lower_bound": _bound(lower),
        "age_upper_bound": _bound(upper),
    }
    if district is not None:
        metadata["congressional_district_geoid"] = district
    return TargetSpec(
        name=name,
        entity="household",
        measure=name,
        value=value,
        source="property",
        family="census_population",
        metadata=metadata,
    )


def _state_specs(state: str, *, factors=INTERVALS, groups=GROUPS, bands=BANDS):
    """A state's Census groups and its two districts' bands.

    Each group is its interval's factor times the districts' residents of its
    ages, so the factor of each interval is ``factors[interval]``.
    """

    specs = []
    per_year = math.fsum(PER_YEAR.values())
    for lower, upper in groups:
        value = per_year * _width(lower, upper) * factors[_interval_of(lower)]
        specs.append(
            _spec(
                f"pep.{state}.age_{_bound(lower)}_{_bound(upper)}",
                value,
                level="state",
                record_set=US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
                state=state,
                lower=lower,
                upper=upper,
            )
        )
    for district, residents in PER_YEAR.items():
        geoid = f"{state}{district}"
        for lower, upper in bands:
            specs.append(
                _spec(
                    f"acs.{geoid}.age_{_bound(lower)}_{_bound(upper)}",
                    residents * _width(lower, upper),
                    level="congressional_district",
                    record_set=US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID,
                    state=state,
                    lower=lower,
                    upper=upper,
                    district=geoid,
                )
            )
    return specs


def _nest(specs, *, crosswalk=None):
    return target_nesting.nest_district_age_bands(
        specs,
        crosswalk=crosswalk,
        state_record_set_spec_id=US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
        district_record_set_spec_id=US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID,
    )


def test_each_band_takes_the_factor_of_its_state_and_interval() -> None:
    given = [
        *_state_specs("06"),
        *_state_specs("12", factors=dict.fromkeys(INTERVALS, 1.0)),
    ]
    out, receipt = _nest(given)
    before = {spec.name: spec for spec in given}
    assert [spec.name for spec in out] == [spec.name for spec in given]
    nested = [spec for spec in out if spec.name.startswith("acs.")]
    assert len(nested) == 2 * 2 * len(BANDS)
    for spec in nested:
        lower = float(spec.metadata["age_lower_bound"])
        interval = _interval_of(lower)
        state = spec.metadata["state_fips"]
        factor = INTERVALS[interval] if state == "06" else 1.0
        assert math.isclose(float(spec.metadata[FACTOR_KEY]), factor, rel_tol=1e-12)
        assert float(spec.metadata[VALUE_BEFORE_KEY]) == before[spec.name].value
        assert math.isclose(spec.value, before[spec.name].value * factor, rel_tol=1e-12)
        # The band names the state's groups of its interval, youngest first.
        assert parents_of(spec) == tuple(
            f"pep.{state}.age_{_bound(group[0])}_{_bound(group[1])}"
            for group in GROUPS
            if interval[0] <= group[0] and group[1] <= interval[1]
        )
        assert spec.metadata[PARENTS_KEY] == ",".join(parents_of(spec))
    # The state groups keep their values.
    for spec in out:
        if spec.name.startswith("pep."):
            assert spec is before[spec.name]
    # Each (state, interval) block adds up to the sum of its groups.
    blocks = target_nesting.district_age_block_closure(
        out, rtol=us_bridge_closure_rtol(DISTRICT_AGE)
    )
    assert len(blocks) == 2 * len(INTERVALS)
    assert all(block["ok"] for block in blocks)
    assert receipt["states"] == 2
    assert receipt["district_rows"] == len(nested)
    assert receipt["bridge"]["bridge_id"] == DISTRICT_AGE
    assert [entry["ages"] for entry in receipt["intervals"]] == [
        [repr(float(lower)), repr(float(upper))] for lower, upper in INTERVALS
    ]
    assert {entry["states"] for entry in receipt["intervals"]} == {2}


def test_no_district_band_leaves_the_specs_as_they_are() -> None:
    given = [spec for spec in _state_specs("06") if spec.name.startswith("pep.")]
    out, receipt = _nest(given)
    assert receipt is None
    assert out == given


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        (
            _state_specs("06", bands=tuple(band for band in BANDS if band != (10, 15))),
            "district age bands of state 06 do not run without a gap",
        ),
        (
            _state_specs("06", groups=(*GROUPS[:-1], (70, INF))),
            "Census age groups of state 06 do not run without a gap",
        ),
        (
            [spec for spec in _state_specs("06") if spec.name.startswith("acs.")],
            "which have no age group",
        ),
        # A factor of 1.5 is outside the declared bound (+25%), which refuses.
        (
            _state_specs("06", factors={**INTERVALS, (25, 35): 1.5}),
            "by 1.5 on their input totals",
        ),
    ],
)
def test_the_pass_refuses_bands_it_cannot_divide(specs, message) -> None:
    with pytest.raises(ValueError, match=message):
        _nest(specs)


def test_a_district_of_the_plan_with_no_band_is_refused() -> None:
    crosswalk = pd.DataFrame(
        {
            "source_geography_id": [f"5001800US06{d:02d}" for d in (1, 2, 3)],
            "target_geography_id": [f"5001900US06{d:02d}" for d in (1, 2, 3)],
        }
    )
    with pytest.raises(ValueError):
        _nest(_state_specs("06"), crosswalk=crosswalk)
    # With the plan's two districts the pass runs.
    out, _receipt = _nest(_state_specs("06"), crosswalk=crosswalk.iloc[:2])
    assert all(
        PARENTS_KEY in spec.metadata for spec in out if spec.name.startswith("acs.")
    )


def test_the_compile_builds_the_district_bands_only_with_the_state_groups() -> None:
    with pytest.raises(ValueError, match="needs state_age_band_targets"):
        compile_us_fiscal_target_registry(
            [], state_age_band_targets=False, district_age_band_targets=True
        )
    district = {
        "layout": {"record_set_spec_id": US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID}
    }
    state = {"layout": {"record_set_spec_id": US_STATE_AGE_BAND_RECORD_SET_SPEC_ID}}
    assert is_us_district_age_band_fact(district)
    assert not is_us_district_age_band_fact(state)
    assert is_us_state_age_band_fact(state) and not is_us_state_age_band_fact(district)


@pytest.mark.parametrize(
    ("geography_id", "geoid"),
    [
        # The Census Bureau numbers DC's non-voting seat 98; the households
        # carry it at seat 00.
        ("5001900US1198", "1100"),
        ("5001900US0601", "0601"),
        ("5001800US1100", "1100"),
        # Puerto Rico's district has no state row.
        ("5001900US7298", None),
    ],
)
def test_a_district_fact_reads_dcs_seat_at_00(geography_id, geoid) -> None:
    fact = {"geography": {"level": "congressional_district", "id": geography_id}}
    assert fiscal_targets._congressional_district_geoid(fact) == geoid


# --------------------------------------------------------------------------
# The pinned feed


def _pinned_feed() -> str:
    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip("set MICROCOSM_US_CHRONICLE_FACTS to the pinned feed")
    return feed


def _load_tool(name: str):
    path = _TEST_PATHS.repository / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_district_age", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_pinned_feeds_district_bands_follow_the_rule() -> None:
    """The local compile of the pinned feed: every district's eighteen bands
    (435 districts and DC's seat at 00; Puerto Rico's leaves), each nested in
    its state's groups of eight intervals, within the declared bound."""

    feed = _pinned_feed()
    registry, _substitutions = _load_tool(
        "build_us_acs_local_release"
    )._compiled_fiscal_registry(feed)
    bands = [
        spec
        for spec in registry.specs
        if spec.metadata.get("ledger_layout_record_set_spec_id")
        == US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID
    ]
    districts = {spec.metadata["congressional_district_geoid"] for spec in bands}
    assert len(bands) == 18 * 436 and len(districts) == 436
    assert "1100" in districts and not any(d.startswith("72") for d in districts)
    assert all(parents_of(spec) for spec in bands)
    blocks = target_nesting.district_age_block_closure(
        registry.specs, rtol=us_bridge_closure_rtol(DISTRICT_AGE)
    )
    assert len(blocks) == 51 * 8 and all(block["ok"] for block in blocks)
    factors = [float(spec.metadata[FACTOR_KEY]) for spec in bands]
    assert 0.8 <= min(factors) and max(factors) <= 1.25

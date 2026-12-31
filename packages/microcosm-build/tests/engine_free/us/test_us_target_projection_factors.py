"""The targets' projection factors, shared with the PUF donor (microcosm#1248).

``TargetProjectionFactors`` must give the factor that the target aging gives a
target of the same SOI measure and periods, so a donor anchor and the targets
that bind its column carry one projection (ruling R6: one series per concept).
"""

from __future__ import annotations

import pytest

from microcosm.build.us_runtime.target_aging import (
    _TARGET_ROLE_TO_CBO_INCOME_SOURCE,
    AGING_MODEL_VERSION,
    TargetProjectionFactors,
    age_us_dollar_targets,
    soi_measure_income_source,
)
from microcosm.calibrate import TargetRegistry, TargetSpec
from test_support.microcosm_build.us_fiscal_targets import (
    _cbo_income_source_projection_fact,
    pinned_feed_facts,  # noqa: F401 (fixture)
    pinned_feed_national_state_surface,  # noqa: F401 (fixture)
)

_ENTITY_LEGS = (
    "partnership_net_income_amount",
    "partnership_net_loss_amount",
    "s_corporation_net_income_amount",
    "s_corporation_net_loss_amount",
)
_PINNED_BUSINESS_MEASURES = (
    *_ENTITY_LEGS,
    "partnership_scorp_income_amount",
    "schedule_c_income_amount",
)
_BUSINESS_MEASURES = (
    *_PINNED_BUSINESS_MEASURES,
    "business_net_income_amount",
    "business_net_loss_amount",
)


def _facts(*, business_2024: bool = True) -> tuple[dict, ...]:
    facts = [
        _cbo_income_source_projection_fact(2023, "adjusted_gross_income", value=100.0),
        _cbo_income_source_projection_fact(2024, "adjusted_gross_income", value=108.0),
        _cbo_income_source_projection_fact(2023, "net_business_income", value=50.0),
    ]
    if business_2024:
        facts.append(
            _cbo_income_source_projection_fact(2024, "net_business_income", value=56.0)
        )
    return tuple(facts)


def _soi_spec(measure: str) -> TargetSpec:
    return TargetSpec(
        name=f"irs_soi.ty2023.test.all.{measure}",
        entity="tax_unit",
        measure=measure,
        value=1_000_000.0,
        period=2024,
        source="irs_soi",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_period": "2023",
            "source_measure_id": measure,
        },
    )


def test_one_concept_takes_one_series():
    assert AGING_MODEL_VERSION == "1.5.0"  # Program totals and strict series inputs.
    for measure in _BUSINESS_MEASURES:
        assert soi_measure_income_source(measure) == "net_business_income"
    assert soi_measure_income_source("taxable_interest_amount") == (
        "adjusted_gross_income"
    )

    factors = TargetProjectionFactors(_facts())
    for measure in _BUSINESS_MEASURES:
        result = factors.for_soi_measure(measure, source_period=2023, build_period=2024)
        assert result is not None
        assert result.factor == pytest.approx(56.0 / 50.0, rel=1e-12)
        assert result.income_source == "net_business_income"
        assert not result.fell_back
    interest = factors.for_soi_measure(
        "taxable_interest_amount", source_period=2023, build_period=2024
    )
    assert interest.factor == pytest.approx(1.08, rel=1e-12)


def test_the_public_factor_is_the_factor_the_targets_get():
    measures = (*_BUSINESS_MEASURES, "taxable_interest_amount", "wages_salaries_amount")
    for facts in (_facts(), _facts(business_2024=False)):
        registry = TargetRegistry([_soi_spec(m) for m in measures], country="us")
        aged = age_us_dollar_targets(registry, facts, target_period=2024)
        factors = TargetProjectionFactors(facts)
        for spec in aged.specs:
            measure = spec.metadata["source_measure_id"]
            result = factors.for_soi_measure(
                measure, source_period=2023, build_period=2024
            )
            assert result is not None
            assert float(spec.metadata["aging_factor"]) == pytest.approx(
                result.factor, rel=1e-12
            )
            assert spec.metadata["aging_factor_source"] == result.factor_source


def test_the_agi_default_stands_in_where_the_series_lacks_a_year():
    factors = TargetProjectionFactors(_facts(business_2024=False))
    result = factors.for_soi_measure(
        "partnership_net_loss_amount", source_period=2023, build_period=2024
    )
    assert result.income_source == "adjusted_gross_income"
    assert result.measure_income_source == "net_business_income"
    assert result.fell_back
    assert result.factor == pytest.approx(1.08, rel=1e-12)


def test_same_period_is_one_and_missing_pairs_give_none():
    factors = TargetProjectionFactors(_facts())
    same = factors.for_soi_measure(
        "wages_salaries_amount", source_period=2024, build_period="2024"
    )
    assert same.factor == 1.0
    assert same.factor_source == "source_equals_build"
    assert (
        TargetProjectionFactors(()).for_soi_measure(
            "wages_salaries_amount", source_period=2023, build_period=2024
        )
        is None
    )
    with pytest.raises(ValueError, match="must be years"):
        factors.for_soi_measure(
            "wages_salaries_amount", source_period="", build_period=2024
        )


def test_pinned_feed_targets_and_the_public_factor_agree(
    pinned_feed_facts,  # noqa: F811
    pinned_feed_national_state_surface,  # noqa: F811
):
    """Every aged TY2023 SOI target carries the public factor of its measure."""

    registry, _, _ = pinned_feed_national_state_surface
    factors = TargetProjectionFactors(pinned_feed_facts)
    checked = set()
    for spec in registry.specs:
        metadata = spec.metadata
        if (
            spec.family != "irs_soi"
            or metadata.get("basis") != "projection"
            or metadata.get("source_period") != "2023"
            or metadata.get("target_role") in _TARGET_ROLE_TO_CBO_INCOME_SOURCE
        ):
            continue
        measure = metadata["source_measure_id"]
        result = factors.for_soi_measure(measure, source_period=2023, build_period=2024)
        assert result is not None, measure
        assert float(metadata["aging_factor"]) == pytest.approx(
            result.factor, rel=1e-12
        ), spec.name
        checked.add(measure)
    assert set(_PINNED_BUSINESS_MEASURES) <= checked

    # The fixed example of ruling R6: the Table 1.4 entity legs take the net
    # business income factor that the Historic Table 2 total takes.
    business = factors.for_soi_measure(
        "partnership_scorp_income_amount", source_period=2023, build_period=2024
    )
    assert business.income_source == "net_business_income"
    for measure in _ENTITY_LEGS:
        leg = factors.for_soi_measure(measure, source_period=2023, build_period=2024)
        assert leg.factor == business.factor
        assert leg.income_source == "net_business_income"


@pytest.mark.parametrize("bad", [None, "missing", float("nan")])
@pytest.mark.parametrize(
    "link", ["cbo_build", "cbo_source", "cbo_bridge", "soi_source", "soi_bridge"]
)
def test_invalid_projection_names_fact_before_fallback(link, bad):
    from test_support.microcosm_build.us_fiscal_targets import _soi_national_actual_fact

    facts = {
        "cbo_build": _facts()[3],
        "cbo_source": _facts()[2],
        "cbo_bridge": _facts()[0],
        "soi_source": _soi_national_actual_fact(2022, value=80),
        "soi_bridge": _soi_national_actual_fact(2023, value=100),
    }
    facts[link]["value"] = bad
    with pytest.raises(ValueError, match="finite number") as error:
        TargetProjectionFactors([*facts.values(), _facts()[1]])
    assert facts[link]["lineage"]["source_record_id"] in str(error.value)


def test_zero_projection_still_allows_agi_fallback():
    facts = _facts()
    facts[3]["value"] = 0
    result = TargetProjectionFactors(facts).for_soi_measure(
        "business_net_income_amount", source_period=2023, build_period=2024
    )
    assert result.fell_back
    assert result.factor == 1.0800  # 108 / 100

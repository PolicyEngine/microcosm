"""Each pooled FRS year read under its own survey year's rules (microcosm#1765)."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import (
    frs_annual_income,
    frs_disability,
    frs_education_grants,
    frs_spine,
)
from microcosm.build.uk_runtime.frs_pool import (
    UKFRSPooledYearRuleTransform,
    concat_frs_years,
    mint_frs_frame_ids,
    uk_frs_pool,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame

_THREE = ("2022_23", "2023_24", "2024_25")


def test_each_year_matches_widowed_parents_allowance_at_its_own_rate() -> None:
    """DWP's rates: GBP 126.35 in 2022-23, 139.10 in 2023-24, 148.40 in
    2024-25. GBP 135 a week is above the 2022-23 rate, so it is no award of
    the allowance then, and below the later two."""

    weekly = pd.Series([135.0, 126.0])

    assert frs_spine.wpa_rate_match(weekly, survey_year=2022).tolist() == [
        False,
        True,
    ]
    assert frs_spine.wpa_rate_match(weekly, survey_year=2023).tolist() == [True, True]
    assert (
        frs_spine.wpa_rate_match(weekly).tolist()
        == frs_spine.wpa_rate_match(weekly, survey_year=2024).tolist()
    )
    assert frs_spine.WPA_WEEKLY_RATE == frs_spine.WPA_WEEKLY_RATES[2024] == 148.40
    with pytest.raises(ValueError, match="survey year 2021"):
        frs_spine.wpa_rate_match(weekly, survey_year=2021)


def test_each_year_uprates_leavers_pay_over_its_own_survey_window() -> None:
    pins = json.loads(
        files("microcosm.build.uk")
        .joinpath(frs_annual_income.EARNINGS_INDEX_RESOURCE)
        .read_text()
    )["values"][frs_annual_income.EARNINGS_INDEX_PARAMETER]

    assert frs_annual_income.earnings_index_window() == ("2023-01-01", "2024-01-01")
    assert frs_annual_income.earnings_index_window(2024) == (
        "2023-01-01",
        "2024-01-01",
    )
    assert frs_annual_income.earnings_index_window(2022) == (
        "2021-01-01",
        "2022-01-01",
    )
    assert frs_annual_income.load_earnings_growth(2022) == pytest.approx(
        pins["2022-01-01"] / pins["2021-01-01"] - 1
    )
    # The anchor's year is the window a build that names none reads.
    assert (
        frs_annual_income.load_earnings_growth(2024)
        == frs_annual_income.load_earnings_growth()
    )
    with pytest.raises(ValueError, match="pins no"):
        frs_annual_income.load_earnings_growth(2016)


def test_the_disability_stage_reads_the_dwp_rates_of_the_year_it_is_given(
    monkeypatch,
) -> None:
    seen: list[int] = []

    def record(year):
        seen.append(year)
        raise RuntimeError("stop after the year is read")

    monkeypatch.setattr(frs_disability, "uk_dwp_disability_category_rates", record)
    monkeypatch.setattr(
        frs_disability, "_assert_frs_disability_stage_parameters", lambda stage: None
    )

    for survey_year in (2022, None):
        transform = frs_disability.UKFRSDisabilityStageTransform(
            stage=object(), survey_year=survey_year
        )
        with pytest.raises(RuntimeError, match="stop after"):
            transform(object())

    # None reads the year rule, the anchor's survey year.
    assert seen == [2022, 2024]


def test_the_grant_stage_reads_capacity_at_the_year_it_is_given(monkeypatch) -> None:
    periods: list[object] = []

    class _Engine:
        country = "uk"

        def materialize(self, frame, variables, period):
            periods.append(period)
            raise RuntimeError("stop after the period is read")

    monkeypatch.setattr(
        frs_education_grants,
        "_assert_frs_education_grant_stage_parameters",
        lambda stage: None,
    )
    monkeypatch.setattr(
        frs_education_grants, "assert_rules_engine_country", lambda engine, c: None
    )

    for survey_year in (2023, None):
        transform = frs_education_grants.UKFRSEducationGrantSplitStageTransform(
            stage=object(), engine=_Engine(), survey_year=survey_year
        )
        with pytest.raises(RuntimeError, match="stop after"):
            transform(object())

    assert periods == [2023, 2024]


def _year_frame(sernums: list[int]):
    household = pd.DataFrame({"household_id": np.array(sernums, dtype=np.int64)})
    person = pd.DataFrame(
        {
            "person_id": np.array([s * 1000 + 1 for s in sernums], dtype=np.int64),
            "person_household_id": np.array(sernums, dtype=np.int64),
            "person_benunit_id": np.array(
                [s * 100 + 1 for s in sernums], dtype=np.int64
            ),
        }
    )
    benunit = pd.DataFrame(
        {"benunit_id": np.array([s * 100 + 1 for s in sernums], dtype=np.int64)}
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2024",
        household_weights=np.full(len(sernums), 10.0),
    )


def test_a_pooled_year_rule_stage_runs_each_year_at_its_survey_year() -> None:
    pool = uk_frs_pool(_THREE)
    frame = concat_frs_years(
        {
            vintage: mint_frs_frame_ids(_year_frame([3, 8]), pool=pool, vintage=vintage)
            for vintage in pool.vintages
        },
        pool,
    )
    years: list[int] = []

    class _Stage:
        def __init__(self, survey_year):
            years.append(survey_year)
            self.survey_year = survey_year
            self.last_result = {"evidence": survey_year}

        def __call__(self, part):
            person = part.table("person").copy()
            person["rule_year"] = np.full(len(person), self.survey_year)
            return part.replace_tables(person=person)

    transform = UKFRSPooledYearRuleTransform("frs_example", _Stage, pool=pool)

    result = transform(frame)

    assert years == [2024, 2023, 2022]
    assert result.table("person")["rule_year"].tolist() == [
        2024,
        2024,
        2023,
        2023,
        2022,
        2022,
    ]
    assert set(transform.checkpoint_metadata()["evidence"]["frs_years"]) == set(_THREE)


def test_the_legacy_proxies_read_the_jsa_rule_at_the_year_they_are_given(
    monkeypatch, tmp_path: Path
) -> None:
    from microcosm.build.uk_runtime import frs_legacy_proxies

    asked: list[object] = []

    def policy(year):
        asked.append(year)
        raise RuntimeError("stop after the year is read")

    class _Engine:
        country = "uk"

        def materialize(self, frame, variables, period):
            return {"state_pension_age": np.zeros(1)}

    monkeypatch.setattr(frs_legacy_proxies, "uk_legacy_jsa_policy", policy)
    monkeypatch.setattr(
        frs_legacy_proxies, "assert_rules_engine_country", lambda engine, c: None
    )
    frame = _year_frame([3])
    for survey_year in (2022, None):
        transform = frs_legacy_proxies.UKFRSLegacyProxiesStageTransform(
            tmp_path, stage=object(), engine=_Engine(), survey_year=survey_year
        )
        with pytest.raises(RuntimeError, match="stop after"):
            transform(frame)

    # None reads the frame's period, the anchor's year.
    assert asked == [2022, "2024"]


def test_every_survey_year_rule_before_the_ager_runs_once_per_frs_year() -> None:
    """Plan commit 9's audit (microcosm#1765). A stage that reads a survey-year
    rule before ``frs_year_aging`` sees each pooled year's rows in their own
    money, so it must run once per FRS year at that year's rules, as
    ``frs_disability`` and ``frs_education_grant_split`` do. Every later
    reader sees the anchor year's money, where the anchor's rules are right."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime import graph_kernels

    stages = load_country_spec("uk").sources.stages
    names = [stage.stage for stage in stages]
    ager = names.index("frs_year_aging")
    declared = {
        stage.stage
        for stage in stages
        for operation in stage.operations
        if dict(operation.parameters).get("year_rule") == "survey_year"
    }
    package = Path(graph_kernels.__file__).parent
    calling = {
        stage
        for stage, module in graph_kernels._STAGE_MODULES.items()
        if stage in names
        and "resolve_uk_year_rule(" in (package / f"{module}.py").read_text()
    }

    early = {stage for stage in declared | calling if names.index(stage) < ager}
    assert early == {"frs_disability", "frs_education_grant_split"}


def test_the_pooled_spine_runs_each_year_rule_reader_at_its_own_year() -> None:
    """The audit's other half (microcosm#1765). The spine build wraps each
    early survey-year reader per pooled year, and hands each raw-tab stage
    that reads a survey year its own; and the year constants read before the
    ager are the anchor's period, right for every row: ``TIME_PERIOD`` names
    the frame's period, and ``FRS_COUNCIL_TAX_BUILD_PERIOD`` is read by the
    Scottish levelling stage, after the ager."""
    import inspect
    import re

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime import frs_council_tax, frs_spine, spine_build
    from microcosm.build.uk_runtime.frs_pool import (
        UKFRSPooledYearRuleTransform,
        uk_frs_pool,
    )
    from microcosm.build.uk_runtime.frs_release import load_uk_frs_release

    pool = uk_frs_pool(("2022_23", "2023_24", "2024_25"))
    assert isinstance(
        spine_build._frs_year_rules(
            lambda year: year, stage="frs_disability", pool=pool
        ),
        UKFRSPooledYearRuleTransform,
    )
    assert spine_build._frs_year_rules(
        lambda year: ("one year", year), stage="frs_disability", pool=uk_frs_pool()
    ) == ("one year", None)
    source = inspect.getsource(spine_build.prepare_uk_spine_execution)
    for stage in ("frs_disability", "frs_education_grant_split"):
        assert re.search(rf'"{stage}": _frs_year_rules\(', source), stage
    for stage in ("frs_spine", "frs_legacy_proxies", "frs_annual_income_spells"):
        start = source.index(f'"{stage}"')
        factory = source[start : source.index(f'stage="{stage}"', start)]
        assert "survey_year=_frs_survey_year(vintage)" in factory, stage
    names = [stage.stage for stage in load_country_spec("uk").sources.stages]
    assert frs_spine.TIME_PERIOD == load_uk_frs_release().time_period
    assert frs_council_tax.FRS_COUNCIL_TAX_BUILD_PERIOD == pool.anchor_year
    assert names.index(frs_council_tax.SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME) > (
        names.index("frs_year_aging")
    )

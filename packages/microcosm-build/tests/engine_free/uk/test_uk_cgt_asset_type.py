"""The CGT asset-type stage: residential flag, main asset type, receipts."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.stochastic_assignment import (
    stable_identity_uniform,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime import cgt_asset_type
from microcosm.build.uk_runtime.cgt_asset_type import (
    CGT_ASSET_TYPE_COLUMN,
    CGT_ASSET_TYPE_DOMAIN,
    CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES,
    CGT_ASSET_TYPE_NONE,
    CGT_ASSET_TYPE_RESIDENTIAL,
    CGT_ASSET_TYPE_SUB_AEA,
    CGT_BADR_ELIGIBLE_TYPES,
    CGT_BADR_GAINS_COLUMN,
    CGT_BUSINESS_STOCK_SIGNAL,
    CGT_CLAIMANT_STATUSES,
    CGT_RESIDENTIAL_GAINS_COLUMN,
    CGT_RESIDENTIAL_STOCK_SIGNAL,
    CGT_STOCK_HOUSEHOLD_COLUMNS,
    CGT_STOCK_LOG_ODDS,
    CGT_STOCK_PERSON_COLUMNS,
    CGT_STOCK_TYPE_FLOOR,
    CGT_TYPE_STOCK_SIGNALS,
    HMRC_CGT_ASSET_TYPE_RECORD_SETS,
    HMRC_CGT_ASSET_TYPE_RESOURCE,
    HMRC_CGT_TABLE4_BAND_LOWER_BOUNDS,
    UK_CGT_ASSET_TYPE_MASS_CONSERVATION_REASON,
    UK_CGT_ASSET_TYPE_STAGE_NAME,
    HMRCCGTAssetTypeFacts,
    HMRCCGTBADRBand,
    HMRCCGTTable7Type,
    UKCGTBADRParameters,
    _stock_signals,
    assign_uk_cgt_asset_types,
    cgt_asset_type_operation_parameters,
    claimant_status_share_targets,
    fit_type_weights,
    load_hmrc_cgt_asset_type_facts,
    solve_residential_logistic,
    uk_cgt_asset_type_stage_transform,
)
from microcosm.build.uk_runtime.cgt_imputation import (
    UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS,
    UKCGTPolicyParameters,
)
from microcosm.build.uk_runtime.cgt_residential_split import (
    split_cgt_residential_households,
)
from microcosm.build.uk_runtime.content_identity import uk_frame_content_identity
from microcosm.build.uk_runtime.ledger_fact_vendoring import load_vendored_resource
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.frame import Frame
from test_support.microcosm_build.frame_contents import (
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.step_table_sharing import (
    SharingStep,
    check_input_unchanged_and_receipts_carried,
    check_no_fragmentation_warning,
    check_recorded_contents,
    check_result_shares_unchanged_columns,
)

PARAMETERS = UKCGTPolicyParameters(
    personal_allowance=12_570.0,
    personal_allowance_taper_threshold=100_000.0,
    personal_allowance_taper_rate=0.5,
    annual_exempt_amount=3_000.0,
    instant="2024-06-01",
    source="test",
)
BADR_PARAMETERS = UKCGTBADRParameters(
    lifetime_limit=1_000_000.0, rate=0.10, instant="2024-06-01", source="test"
)

#: Synthetic Table 7 rows shaped like the 2026 release (2023-24).
_SYNTHETIC_TABLE7 = (
    ("listed_shares", "financial", 1_077_000.0, 5.925e9),
    ("unlisted_shares", "financial", 290_000.0, 33.315e9),
    ("other_financial_assets", "financial", 1_097_000.0, 16.086e9),
    (
        "agricultural_commercial_industrial_land_buildings",
        "non_financial",
        13_000.0,
        2.037e9,
    ),
    (CGT_ASSET_TYPE_RESIDENTIAL, "non_financial", 167_000.0, 9.626e9),
    ("other_non_financial_assets", "non_financial", 20_000.0, 2.872e9),
)


def _synthetic_facts(
    gains: np.ndarray,
    weights: np.ndarray,
    *,
    badr_share: float = 0.1,
    table7=_SYNTHETIC_TABLE7,
    band_overrides: dict[int, tuple[float, float]] | None = None,
) -> HMRCCGTAssetTypeFacts:
    """Facts sized to a synthetic frame, independent of the vendored resource.

    Residential targets are 30% of the liable mass and gains; each Table 4.1
    band claims ``badr_share`` of the liable mass in its range at their mean
    gain (the open top band at the lifetime limit), so the non-residential
    pool needs a small slope; ``band_overrides`` replaces (count, gains).
    """

    liable = gains > PARAMETERS.annual_exempt_amount
    liable_mass = float(weights[liable].sum())
    liable_gains = float((weights * gains)[liable].sum())
    rows = tuple(
        HMRCCGTTable7Type(
            asset_type=name, category=category, disposals=d, proceeds=3 * g, gains=g
        )
        for name, category, d, g in table7
    )
    lowers = HMRC_CGT_TABLE4_BAND_LOWER_BOUNDS
    uppers = (*lowers[1:], None)
    bands = []
    for index, (lower, upper) in enumerate(zip(lowers, uppers, strict=True)):
        top = np.inf if upper is None else upper
        in_band = liable & (gains >= lower) & (gains < top)
        count = badr_share * float(weights[in_band].sum())
        mean = (
            BADR_PARAMETERS.lifetime_limit
            if upper is None
            else float((weights * gains)[in_band].sum())
            / max(float(weights[in_band].sum()), 1e-12)
        )
        count, band_gains = (band_overrides or {}).get(index, (count, count * mean))
        bands.append(
            HMRCCGTBADRBand(
                lower_bound=lower,
                upper_bound=upper,
                taxpayers=count,
                gains=band_gains,
                tax=None,
            )
        )
    return HMRCCGTAssetTypeFacts(
        table8a_taxpayers_total=0.3 * liable_mass,
        table8a_gains_total=0.3 * liable_gains,
        table8a_disposals_total=0.33 * liable_mass,
        table8a_tax_total=0.06 * liable_gains,
        table8b_individuals_taxpayers=1.0,
        table8b_individuals_gains=1.0,
        table8b_all_taxpayers=1.0,
        table8b_all_gains=1.0,
        table7_types=rows,
        table7_total_gains=sum(row.gains for row in rows),
        table7_total_disposals=sum(row.disposals for row in rows),
        table4_bands=tuple(bands),
        table4_individuals_taxpayers=sum(band.taxpayers for band in bands),
        table4_individuals_gains=sum(band.gains for band in bands),
        table4_individuals_tax=0.0,
        table4_trusts_gains=0.0,
        table4_trusts_tax=0.0,
        table4_all_taxpayers=sum(band.taxpayers for band in bands),
        table4_all_gains=sum(band.gains for band in bands),
        table4_all_tax=0.0,
        resource="synthetic.json",
        resource_sha256="synthetic",
        source_commit="synthetic",
    )


def _frame(gains, *, weights=None, time_period: str = "2024", stocks=None) -> Frame:
    """A one-person-per-household frame; ``stocks`` sets stock signal columns.

    Every stock signal column the stage reads is present and zero unless
    ``stocks`` gives its values.
    """
    rows = len(gains)
    person = pd.DataFrame(
        {
            "person_id": np.arange(rows, dtype="int64"),
            "person_household_id": np.arange(rows, dtype="int64"),
            "person_benunit_id": np.arange(rows, dtype="int64"),
            "capital_gains": np.asarray(gains, dtype=float),
            "age": np.full(rows, 45, dtype="int64"),
        }
    )
    for column in (*UK_CGT_TAXABLE_INCOME_PROXY_COMPONENTS, *CGT_STOCK_PERSON_COLUMNS):
        person[column] = 0.0
    household = pd.DataFrame(
        {
            "household_id": np.arange(rows, dtype="int64"),
            "household_weight": (
                np.full(rows, 60.0)
                if weights is None
                else np.asarray(weights, dtype=float)
            ),
            "region": np.full(rows, "LONDON", dtype=object),
        }
    )
    for column in CGT_STOCK_HOUSEHOLD_COLUMNS:
        household[column] = 0.0
    for column, values in (stocks or {}).items():
        table = person if column in CGT_STOCK_PERSON_COLUMNS else household
        assert column in (*CGT_STOCK_PERSON_COLUMNS, *CGT_STOCK_HOUSEHOLD_COLUMNS)
        table[column] = np.asarray(values, dtype=float)
    benunit = pd.DataFrame({"benunit_id": np.arange(rows, dtype="int64")})
    return uk_national_frame(
        person=person, benunit=benunit, household=household, time_period=time_period
    )


def _split(frame: Frame, facts: HMRCCGTAssetTypeFacts) -> Frame:
    """The frame the asset-type stage sees: the residential split's arms."""

    return split_cgt_residential_households(
        frame, facts=facts, parameters=PARAMETERS
    ).frame


def _assign(frame: Frame, facts, parameters, badr_parameters, **kwargs):
    """Run the residential split, then the asset-type assignment."""

    return assign_uk_cgt_asset_types(
        _split(frame, facts), facts, parameters, badr_parameters, **kwargs
    )


def _synthetic_gains(rows: int = 20_000, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gains = np.where(rng.random(rows) < 0.8, np.exp(rng.normal(10.5, 1.8, rows)), 0.0)
    gains[:50] = -1_000.0
    return gains


class TestVendoredFacts:
    def test_committed_resource_types_and_restates_table_8a(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()

        assert facts.table8a_taxpayers_total == 205_000.0
        assert facts.table8a_gains_total == 12_914_000_000.0
        assert facts.table8b_individuals_taxpayers == 171_000.0
        assert facts.table8b_all_taxpayers == 173_000.0
        assert facts.residential_taxpayers_individuals_basis == pytest.approx(
            205_000.0 * 171_000.0 / 173_000.0
        )
        assert facts.residential_gains_individuals_basis == pytest.approx(
            12_914_000_000.0 * 10_337_000_000.0 / 10_904_000_000.0
        )
        assert {row.asset_type for row in facts.table7_types} == {
            CGT_ASSET_TYPE_RESIDENTIAL,
            *CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES,
        }
        shares = facts.non_residential_gains_shares()
        assert sum(shares.values()) == pytest.approx(1.0)
        assert shares["unlisted_shares"] > 0.5
        assert facts.table7_type("listed_shares").mean_gain_per_disposal < 10_000.0
        assert facts.table7_type("unlisted_shares").mean_gain_per_disposal > 100_000.0

    def test_every_declared_record_set_is_present(self) -> None:
        payload = load_vendored_resource(HMRC_CGT_ASSET_TYPE_RESOURCE)
        record_sets = {row["layout"]["record_set_id"] for row in payload["rows"]}

        assert record_sets == set(HMRC_CGT_ASSET_TYPE_RECORD_SETS)
        assert payload["consumers"] == ["uk_runtime.cgt_asset_type"]

    def test_refuses_a_resource_from_another_feed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = copy.deepcopy(load_vendored_resource(HMRC_CGT_ASSET_TYPE_RESOURCE))
        payload["source_fact_feed"]["facts_sha256"] = "0" * 64
        monkeypatch.setattr(
            cgt_asset_type, "load_vendored_resource", lambda _name: payload
        )

        with pytest.raises(ValueError, match="differs from the committed UK pin"):
            load_hmrc_cgt_asset_type_facts()

    def test_refuses_rows_from_another_workbook(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = copy.deepcopy(load_vendored_resource(HMRC_CGT_ASSET_TYPE_RESOURCE))
        for row in payload["rows"]:
            if row["layout"]["record_set_id"].endswith("table8a.ty2024"):
                row["source"]["source_sha256"] = "f" * 64
        monkeypatch.setattr(
            cgt_asset_type, "load_vendored_resource", lambda _name: payload
        )

        with pytest.raises(ValueError, match="other than the pinned"):
            load_hmrc_cgt_asset_type_facts()

    def test_committed_resource_types_table_4_1(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()

        bands = facts.table4_bands
        assert tuple(band.lower_bound for band in bands) == (
            HMRC_CGT_TABLE4_BAND_LOWER_BOUNDS
        )
        assert bands[-1].upper_bound is None
        assert all(
            band.upper_bound == following.lower_bound
            for band, following in zip(bands, bands[1:], strict=False)
        )
        assert [band.taxpayers for band in bands] == [
            5_000.0,
            8_000.0,
            6_000.0,
            8_000.0,
            11_000.0,
            8_000.0,
            8_000.0,
            7_000.0,
        ]
        assert bands[-1].gains == 6_787_000_000.0
        assert facts.table4_individuals_taxpayers == 61_000.0
        assert facts.table4_individuals_gains == 18_443_000_000.0
        assert facts.table4_individuals_tax == 1_821_000_000.0
        assert facts.table4_trusts_gains == 32_000_000.0
        assert facts.table4_all_gains == 18_475_000_000.0
        assert sum(band.gains for band in bands) == facts.table4_individuals_gains

    def test_refuses_table_4_rows_from_another_workbook(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = copy.deepcopy(load_vendored_resource(HMRC_CGT_ASSET_TYPE_RESOURCE))
        for row in payload["rows"]:
            if row["layout"]["record_set_id"].endswith("table4_1.ty2024.main"):
                row["source"]["source_sha256"] = "f" * 64
        monkeypatch.setattr(
            cgt_asset_type, "load_vendored_resource", lambda _name: payload
        )

        with pytest.raises(ValueError, match="Table 4 rows trace"):
            load_hmrc_cgt_asset_type_facts()

    def test_refuses_a_drifted_table_4_band_roster(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = copy.deepcopy(load_vendored_resource(HMRC_CGT_ASSET_TYPE_RESOURCE))
        payload["rows"] = [
            row
            for row in payload["rows"]
            if row["dimensions"].get("cgt_badr_ir_gain_band") != "gain_25000_to_49999"
        ]
        monkeypatch.setattr(
            cgt_asset_type, "load_vendored_resource", lambda _name: payload
        )

        with pytest.raises(ValueError, match="band roster drifted"):
            load_hmrc_cgt_asset_type_facts()

    def test_refuses_a_drifted_asset_type_roster(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = copy.deepcopy(load_vendored_resource(HMRC_CGT_ASSET_TYPE_RESOURCE))
        for row in payload["rows"]:
            if row["dimensions"].get("cgt_asset_type") == "listed_shares":
                row["dimensions"]["cgt_asset_type"] = "quoted_shares"
        monkeypatch.setattr(
            cgt_asset_type, "load_vendored_resource", lambda _name: payload
        )

        with pytest.raises(ValueError, match="asset-type roster drifted"):
            load_hmrc_cgt_asset_type_facts()


class TestResidentialSolve:
    def test_meets_both_targets_in_expectation(self) -> None:
        gains = np.exp(np.random.default_rng(3).normal(10.5, 1.8, 5_000))
        weights = np.full(gains.size, 60.0)
        count_target = 0.35 * weights.sum()
        gains_target = 0.12 * (weights * gains).sum()

        a, b, centre = solve_residential_logistic(
            gains, weights, count_target=count_target, gains_target=gains_target
        )
        probabilities = 1.0 / (1.0 + np.exp(-(a + b * (np.log(gains) - centre))))

        assert (weights * probabilities).sum() == pytest.approx(count_target, rel=1e-6)
        assert (weights * gains * probabilities).sum() == pytest.approx(
            gains_target, rel=1e-6
        )
        # Residential gainers are small relative to the whole: negative slope.
        assert b < 0

    def test_refuses_unattainable_targets(self) -> None:
        gains = np.exp(np.random.default_rng(3).normal(10.5, 1.0, 500))
        weights = np.full(gains.size, 10.0)

        with pytest.raises(ValueError, match="not below the liable taxpayer mass"):
            solve_residential_logistic(
                gains, weights, count_target=weights.sum(), gains_target=1.0
            )
        with pytest.raises(ValueError, match="not below the liable gains mass"):
            solve_residential_logistic(
                gains,
                weights,
                count_target=1.0,
                gains_target=(weights * gains).sum(),
            )
        # A mean far above what the largest gains can carry at this count.
        with pytest.raises(ValueError, match="outside the range"):
            solve_residential_logistic(
                gains,
                weights,
                count_target=0.5 * weights.sum(),
                gains_target=0.999 * (weights * gains).sum(),
            )


class TestSlopeBracket:
    """The slope search leaves [-12, 12] only where that bracket cannot reach the target."""

    @staticmethod
    def _band() -> tuple[np.ndarray, np.ndarray]:
        # One narrow band of gains, as a Table 4.1 band pool is.
        rng = np.random.default_rng(7)
        gains = np.exp(rng.uniform(np.log(500_000.0), np.log(999_999.0), 300))
        return gains, rng.uniform(20.0, 60.0, gains.size)

    @staticmethod
    def _targets_at(
        gains: np.ndarray, weights: np.ndarray, *, slope: float
    ) -> tuple[float, float]:
        """The count and gains of a logistic of this slope that flags 30% of the weight."""
        log_gains = np.log(gains) - np.average(np.log(gains), weights=weights)
        count = 0.3 * float(weights.sum())

        def flagged(intercept: float) -> np.ndarray:
            return weights / (1.0 + np.exp(-(intercept + slope * log_gains)))

        low, high = -400.0, 400.0
        for _ in range(200):
            mid = 0.5 * (low + high)
            if flagged(mid).sum() < count:
                low = mid
            else:
                high = mid
        return count, float((flagged(0.5 * (low + high)) * gains).sum())

    @staticmethod
    def _solve_recording_slopes(
        monkeypatch: pytest.MonkeyPatch,
        gains: np.ndarray,
        weights: np.ndarray,
        count: float,
        gains_target: float,
    ) -> tuple[tuple[float, float, float], list[float]]:
        tried: list[float] = []
        solve_a = cgt_asset_type._solve_a

        def recording(*args, **kwargs):
            tried.append(float(kwargs["b"]))
            return solve_a(*args, **kwargs)

        monkeypatch.setattr(cgt_asset_type, "_solve_a", recording)
        solved = solve_residential_logistic(
            gains, weights, count_target=count, gains_target=gains_target
        )
        return solved, tried

    def test_a_target_past_the_default_bracket_solves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gains, weights = self._band()
        count, gains_target = self._targets_at(gains, weights, slope=20.0)

        (a, b, centre), tried = self._solve_recording_slopes(
            monkeypatch, gains, weights, count, gains_target
        )
        probabilities = 1.0 / (1.0 + np.exp(-(a + b * (np.log(gains) - centre))))

        assert b == pytest.approx(20.0, rel=1e-4)
        assert (weights * probabilities).sum() == pytest.approx(count, rel=1e-6)
        assert (weights * gains * probabilities).sum() == pytest.approx(
            gains_target, rel=1e-6
        )
        assert max(abs(slope) for slope in tried) > 12.0

    def test_a_target_inside_the_default_bracket_never_leaves_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gains, weights = self._band()
        count, gains_target = self._targets_at(gains, weights, slope=6.0)

        (_, b, _), tried = self._solve_recording_slopes(
            monkeypatch, gains, weights, count, gains_target
        )

        assert b == pytest.approx(6.0, rel=1e-4)
        assert max(abs(slope) for slope in tried) <= 12.0


class TestTypeWeights:
    def test_reproduces_the_share_targets(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        gains = np.exp(np.random.default_rng(5).normal(11.0, 1.5, 4_000))
        weights = np.full(gains.size, 30.0)
        medians = {
            asset_type: facts.table7_type(asset_type).mean_gain_per_disposal
            for asset_type in CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES
        }
        targets = facts.non_residential_gains_shares()

        type_weights, probabilities, iterations = fit_type_weights(
            gains, weights, medians=medians, share_targets=targets
        )

        assert probabilities.shape == (gains.size, 5)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        achieved = ((weights * gains)[:, None] * probabilities).sum(axis=0) / (
            weights * gains
        ).sum()
        for index, asset_type in enumerate(CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES):
            assert achieved[index] == pytest.approx(targets[asset_type], abs=1e-5)
        assert type_weights.sum() == pytest.approx(1.0)
        assert iterations < 100


class TestTypeRestriction:
    def test_restricted_persons_draw_only_their_allowed_types(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        gains = np.exp(np.random.default_rng(7).normal(11.0, 1.5, 4_000))
        weights = np.full(gains.size, 30.0)
        medians = {
            asset_type: facts.table7_type(asset_type).mean_gain_per_disposal
            for asset_type in CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES
        }
        targets = facts.non_residential_gains_shares()
        allowed = np.ones((gains.size, 5), dtype=bool)
        restricted = np.zeros(gains.size, dtype=bool)
        restricted[::7] = True
        eligible = np.isin(
            np.asarray(CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES), CGT_BADR_ELIGIBLE_TYPES
        )
        allowed[restricted] = eligible

        _, probabilities, _ = fit_type_weights(
            gains, weights, medians=medians, share_targets=targets, allowed=allowed
        )

        assert (probabilities[restricted][:, ~eligible] == 0.0).all()
        achieved = ((weights * gains)[:, None] * probabilities).sum(axis=0) / (
            weights * gains
        ).sum()
        for index, asset_type in enumerate(CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES):
            assert achieved[index] == pytest.approx(targets[asset_type], abs=1e-5)

    def test_refuses_a_fit_that_does_not_converge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        gains = np.exp(np.random.default_rng(5).normal(11.0, 1.5, 1_000))
        medians = {
            asset_type: facts.table7_type(asset_type).mean_gain_per_disposal
            for asset_type in CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES
        }
        monkeypatch.setattr(cgt_asset_type, "_SHARE_FIT_ITERATIONS", 1)

        with pytest.raises(ValueError, match="did not reach"):
            fit_type_weights(
                gains,
                np.full(gains.size, 30.0),
                medians=medians,
                share_targets=facts.non_residential_gains_shares(),
            )

    def test_refuses_a_person_with_no_allowed_type(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        gains = np.array([10_000.0, 20_000.0])
        allowed = np.ones((2, 5), dtype=bool)
        allowed[1] = False
        medians = {
            asset_type: facts.table7_type(asset_type).mean_gain_per_disposal
            for asset_type in CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES
        }

        with pytest.raises(ValueError, match="at least one asset type"):
            fit_type_weights(
                gains,
                np.ones(2),
                medians=medians,
                share_targets=facts.non_residential_gains_shares(),
                allowed=allowed,
            )


class TestBADRClaims:
    def _run(self, gains=None, weights=None, **kwargs):
        gains = _synthetic_gains() if gains is None else gains
        weights = np.full(gains.size, 60.0) if weights is None else weights
        facts = kwargs.pop("facts", None) or _synthetic_facts(gains, weights)
        frame = _frame(gains, weights=weights, stocks=kwargs.pop("stocks", None))
        result, summary = _assign(
            frame, facts, PARAMETERS, kwargs.pop("badr", BADR_PARAMETERS), **kwargs
        )
        person = result.table("person")
        # The split adds the residential arms, so the gains are read back
        # from the classified frame to stay aligned with its rows; the
        # household stock signals ride along for the stock-conditioning cases.
        household = result.table("household")
        person = person.merge(
            household[["household_id", *CGT_STOCK_HOUSEHOLD_COLUMNS]],
            left_on="person_household_id",
            right_on="household_id",
            how="left",
        )
        return person["capital_gains"].to_numpy(dtype=float), person, summary.evidence()

    def test_every_band_meets_its_targets_within_the_walk_bound(self) -> None:
        gains, person, evidence = self._run()
        qualifying = person[CGT_BADR_GAINS_COLUMN].to_numpy()
        types = person[CGT_ASSET_TYPE_COLUMN].to_numpy()
        residential = person[CGT_RESIDENTIAL_GAINS_COLUMN].to_numpy()
        claimant = qualifying > 0.0
        limit = BADR_PARAMETERS.lifetime_limit

        bands = evidence["badr"]["bands"]
        assert [band["lower_bound"] for band in bands] == list(
            HMRC_CGT_TABLE4_BAND_LOWER_BOUNDS
        )
        for band in bands:
            assert band["skipped"] is False
            assert band["expected_count"] == pytest.approx(
                band["count_target"], rel=1e-6
            )
            assert band["expected_gains"] == pytest.approx(
                band["gains_target"], rel=1e-6
            )
            assert abs(band["achieved_count"] - band["expected_count"]) <= band[
                "max_pool_weight"
            ] * (1 + 1e-9)
            if band["qualifying_amount"] == "lifetime_limit":
                assert band["achieved_gains"] == pytest.approx(
                    limit * band["achieved_count"]
                )
            else:
                bound = band["max_pool_weight"] * (
                    2 * band["pool_max_gain"] - band["pool_min_gain"]
                )
                assert abs(band["achieved_gains"] - band["expected_gains"]) <= bound
        # Below the limit the whole net gain qualifies; at the top, the limit.
        below = claimant & (gains < limit)
        assert (qualifying[below] == gains[below]).all()
        assert (qualifying[claimant & (gains >= limit)] == limit).all()
        assert (qualifying[claimant] <= gains[claimant]).all()
        assert (qualifying[~claimant] == 0.0).all()
        # The type follows the claim, and no claim is residential.
        assert set(types[claimant]) <= set(CGT_BADR_ELIGIBLE_TYPES)
        assert not (claimant & (residential > 0.0)).any()
        assert set(evidence["badr"]["invariants"].values()) == {0}
        assert evidence["seeds"]["badr_flag"] == 555
        assert evidence["asset_type"]["share_fit_converged"] is True
        assert evidence["badr"]["totals"]["achieved_rows"] == int(claimant.sum())

    def test_relief_rate_tax_takes_the_exempt_amount_last(self) -> None:
        tax = cgt_asset_type._relief_rate_tax(
            np.array([50_000.0, 30_000.0, 1_000_000.0, 2_000.0]),
            np.array([50_000.0, 40_000.0, 5_000_000.0, 2_500.0]),
            rate=0.1,
            annual_exempt_amount=3_000.0,
        )

        np.testing.assert_allclose(tax, [4_700.0, 3_000.0, 100_000.0, 0.0])

    def test_a_zero_band_is_skipped_and_an_empty_pool_is_refused(self) -> None:
        gains = _synthetic_gains()
        weights = np.full(gains.size, 60.0)
        skipped = _synthetic_facts(gains, weights, band_overrides={0: (0.0, 0.0)})
        _, _, evidence = self._run(gains, weights, facts=skipped)
        assert evidence["badr"]["bands"][0]["skipped"] is True

        # No net gain between 250,000 and 499,999, yet the band has a target.
        emptied = np.where((gains >= 250_000) & (gains < 500_000), 200_000.0, gains)
        facts = _synthetic_facts(emptied, weights, band_overrides={5: (1_000.0, 3.6e8)})
        with pytest.raises(ValueError, match="250,000 to 499,999"):
            self._run(emptied, weights, facts=facts)

    def test_an_unreachable_band_is_refused_by_name(self) -> None:
        gains = _synthetic_gains()
        weights = np.full(gains.size, 60.0)
        # A mean far above anything in the 10,000 to 24,999 range.
        facts = _synthetic_facts(
            gains, weights, band_overrides={1: (1_000.0, 1_000.0 * 24_990.0)}
        )

        with pytest.raises(ValueError, match="BADR band GBP 10,000 to 24,999"):
            self._run(gains, weights, facts=facts)

    def test_the_top_band_must_start_at_the_lifetime_limit(self) -> None:
        with pytest.raises(ValueError, match="must start at the limit"):
            self._run(
                badr=UKCGTBADRParameters(
                    lifetime_limit=2_000_000.0,
                    rate=0.10,
                    instant="2024-06-01",
                    source="test",
                )
            )

    def test_is_deterministic_and_seed_sensitive(self) -> None:
        _, first, _ = self._run()
        _, second, _ = self._run()
        _, other, _ = self._run(badr_seed=999)

        pd.testing.assert_frame_equal(first, second)
        assert not first[CGT_BADR_GAINS_COLUMN].equals(other[CGT_BADR_GAINS_COLUMN])
        # The residential draw comes first on its own seed and does not move.
        assert first[CGT_RESIDENTIAL_GAINS_COLUMN].equals(
            other[CGT_RESIDENTIAL_GAINS_COLUMN]
        )

    def test_an_inserted_band_moves_no_other_bands_offset_or_claims(self) -> None:
        """Each band's walk offset is an identity-keyed uniform on its bounds
        (microcosm#931), where it was the band's position in one draw of every
        band's offset, so a facts revision that adds a band moved the offset
        of every band after it."""

        gains = _synthetic_gains()
        weights = np.full(gains.size, 60.0)
        pool = np.flatnonzero(gains > PARAMETERS.annual_exempt_amount)
        facts = _synthetic_facts(gains, weights)
        # The GBP 50,000 to 99,999 band split in two, each half claiming a
        # tenth of its pool's mass at the pool's mean gain, as the rest do.
        halves = []
        for lower, upper in ((50_000, 75_000), (75_000, 100_000)):
            in_band = (gains[pool] >= lower) & (gains[pool] < upper)
            mass = float(weights[pool][in_band].sum())
            mean = float((weights * gains)[pool][in_band].sum()) / mass
            halves.append(
                HMRCCGTBADRBand(lower, upper, 0.1 * mass, 0.1 * mass * mean, None)
            )
        split = dataclasses.replace(
            facts,
            table4_bands=tuple(
                band
                for original in facts.table4_bands
                for band in (halves if original.lower_bound == 50_000 else [original])
            ),
        )

        def claims(facts) -> tuple[np.ndarray, dict[tuple, float]]:
            offsets: list[float] = []
            walk = cgt_asset_type._weighted_systematic_flags

            def recording(probabilities, band_weights, order, offset):
                offsets.append(offset)
                return walk(probabilities, band_weights, order, offset)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(cgt_asset_type, "_weighted_systematic_flags", recording)
                qualifying, receipts = cgt_asset_type._assign_badr_claims(
                    gains=gains,
                    person_weight=weights,
                    person_id=np.arange(gains.size),
                    pool_index=pool,
                    facts=facts,
                    badr_parameters=BADR_PARAMETERS,
                    annual_exempt_amount=PARAMETERS.annual_exempt_amount,
                    time_period=2024,
                    seed=555,
                )
            walked = [receipt for receipt in receipts if not receipt["skipped"]]
            assert len(walked) == len(offsets) == len(facts.table4_bands)
            bounds = [(row["lower_bound"], row["upper_bound"]) for row in walked]
            return qualifying, dict(zip(bounds, offsets, strict=True))

        before, offsets = claims(facts)
        after, split_offsets = claims(split)

        kept = set(offsets) - {(50_000, 100_000)}
        assert set(split_offsets) == kept | {(50_000, 75_000), (75_000, 100_000)}
        for bounds in kept:
            assert split_offsets[bounds] == offsets[bounds], bounds
        for (lower, upper), offset in split_offsets.items():
            key = f"{lower}|{'open' if upper is None else upper}"
            salt = "assign_badr_qualifying_gains:offset:2024"
            assert offset == stable_identity_uniform(key, seed=555, salt=salt)
        # The other bands' claimants and qualifying gains are as they were.
        outside = (gains < 50_000) | (gains >= 100_000)
        np.testing.assert_array_equal(after[outside], before[outside])
        assert (before[outside] > 0.0).any()

    def test_a_band_edge_that_is_not_an_integer_is_refused(self) -> None:
        """A band's offset key formats its edges, so a roster whose edges
        arrived as floats (50000.0) would key every band's offset anew, and
        the roster check, which compares edges by value, accepts it; the key
        refuses it instead (microcosm#931)."""

        gains = _synthetic_gains()
        weights = np.full(gains.size, 60.0)
        facts = _synthetic_facts(gains, weights)
        floats = dataclasses.replace(
            facts,
            table4_bands=tuple(
                dataclasses.replace(
                    band,
                    lower_bound=float(band.lower_bound),
                    upper_bound=(
                        None if band.upper_bound is None else float(band.upper_bound)
                    ),
                )
                for band in facts.table4_bands
            ),
        )
        cgt_asset_type._validate_table4(floats)
        with pytest.raises(TypeError, match="edges must be integers"):
            self._run(gains, weights, facts=floats)
        # A NumPy integer edge keys as the Python integer does.
        for band in facts.table4_bands:
            as_numpy = dataclasses.replace(
                band,
                lower_bound=np.int64(band.lower_bound),
                upper_bound=(
                    None if band.upper_bound is None else np.int64(band.upper_bound)
                ),
            )
            assert cgt_asset_type._badr_band_offset(
                as_numpy, seed=555, time_period=2024
            ) == cgt_asset_type._badr_band_offset(band, seed=555, time_period=2024)

    def test_refuses_claims_the_eligible_types_cannot_hold(self) -> None:
        tiny = tuple(
            (
                name,
                category,
                disposals,
                0.01e9 if name in CGT_BADR_ELIGIBLE_TYPES else g,
            )
            for name, category, disposals, g in _SYNTHETIC_TABLE7
        )
        gains = _synthetic_gains()
        weights = np.full(gains.size, 60.0)
        facts = _synthetic_facts(gains, weights, badr_share=0.5, table7=tiny)

        with pytest.raises(ValueError, match="above the Table 7 share"):
            self._run(gains, weights, facts=facts)


class TestStockConditioning:
    """Flags and types lean towards gainers who show the stock they imply."""

    @staticmethod
    def _stocks(rows: int) -> dict[str, np.ndarray]:
        # Each signal marks half the persons, independently of the others and
        # of the gains.
        index = np.arange(rows)
        return {
            "other_residential_property_value": np.where(index % 2 == 0, 1e5, 0.0),
            "corporate_wealth": np.where((index // 2) % 2 == 0, 1e5, 0.0),
            "stocks_and_shares_isa": np.where((index // 4) % 2 == 0, 1e4, 0.0),
            "gross_financial_wealth": np.where((index // 8) % 2 == 0, 1e4, 0.0),
        }

    def test_holders_are_drawn_more_often_while_every_total_holds(self) -> None:
        gains = _synthetic_gains()
        stocks = self._stocks(gains.size)

        _, _, evidence = TestBADRClaims()._run(gains, stocks=stocks)

        residential = evidence["residential"]
        assert residential["achieved_count"] == pytest.approx(
            residential["count_target_individuals_basis"], rel=1e-6
        )
        assert residential["achieved_gains"] == pytest.approx(
            residential["gains_target_individuals_basis"], rel=1e-6
        )
        assert residential["stock_share_liable"] == pytest.approx(0.5, abs=0.02)
        assert residential["stock_share_flagged"] > 0.65
        badr = evidence["badr"]
        for band in badr["bands"]:
            assert band["expected_count"] == pytest.approx(
                band["count_target"], rel=1e-6
            )
            assert band["expected_gains"] == pytest.approx(
                band["gains_target"], rel=1e-6
            )
        assert badr["stock_share_pool"] == pytest.approx(0.5, abs=0.03)
        assert badr["stock_share_claimants"] > 0.65
        assert set(badr["invariants"].values()) == {0}
        asset_type = evidence["asset_type"]
        assert asset_type["share_fit_converged"] is True
        for name in CGT_TYPE_STOCK_SIGNALS:
            shares = asset_type["stock_share_by_type"][name]
            assert shares["typed"] > shares["non_residential_liable"] + 0.1
        # The receipts restate the declared settings; the residential log
        # odds now live in the split stage's logistic receipt.
        assert "stock_log_odds" not in residential
        assert residential["stock_signal"] == CGT_RESIDENTIAL_STOCK_SIGNAL
        assert badr["stock_log_odds"] == CGT_STOCK_LOG_ODDS
        assert badr["stock_signal"] == CGT_BUSINESS_STOCK_SIGNAL
        assert asset_type["stock_type_floor"] == CGT_STOCK_TYPE_FLOOR

    def test_the_open_top_band_leans_without_a_slope(self) -> None:
        gains = _synthetic_gains()
        stocks = self._stocks(gains.size)

        gains, person, evidence = TestBADRClaims()._run(gains, stocks=stocks)

        top = evidence["badr"]["bands"][-1]
        assert top["qualifying_amount"] == "lifetime_limit"
        assert top["logistic_slope"] == 0.0
        assert top["logistic_intercept"] is not None
        assert top["expected_count"] == pytest.approx(top["count_target"], rel=1e-9)
        claimant = person[CGT_BADR_GAINS_COLUMN].to_numpy() > 0
        at_limit = claimant & (gains >= BADR_PARAMETERS.lifetime_limit)
        # The split's arms carry the stock columns, so read them back from
        # the classified frame rather than the pre-split draw.
        business = person["corporate_wealth"].to_numpy(dtype=float) > 0
        assert business[at_limit].mean() > 0.65

    def test_a_loss_making_landlord_shows_the_residential_stock(self) -> None:
        # property_income counts a letting loss as zero (#1081); the landlord
        # carrier keeps the person in the residential signal.
        frame = _frame(
            np.full(3, 5_000.0),
            stocks={
                "property_income": np.array([1.0, 0.0, 0.0]),
                "reports_rent_from_other_property": np.array([1.0, 1.0, 0.0]),
            },
        )

        signals = _stock_signals(frame.table("person"), frame.table("household"))

        assert signals["residential"].tolist() == [True, True, False]

    def test_refuses_a_frame_without_a_stock_column(self) -> None:
        gains = _synthetic_gains(3_000)
        frame = _frame(gains)
        stripped = uk_national_frame(
            person=frame.table("person"),
            benunit=frame.table("benunit"),
            household=frame.table("household").drop(columns=["corporate_wealth"]),
            time_period="2024",
            household_weights=frame.weights_for("household").values,
        )

        with pytest.raises(ValueError, match=r"lacks \['corporate_wealth'\]"):
            _assign(
                stripped,
                _synthetic_facts(gains, np.full(gains.size, 60.0)),
                PARAMETERS,
                BADR_PARAMETERS,
            )

    def test_refuses_a_stock_signal_that_is_not_finite(self) -> None:
        gains = _synthetic_gains(3_000)
        wealth = np.zeros(gains.size)
        wealth[7] = np.nan
        frame = _frame(gains, stocks={"gross_financial_wealth": wealth})

        with pytest.raises(ValueError, match="gross_financial_wealth must be finite"):
            _assign(
                frame,
                _synthetic_facts(gains, np.full(gains.size, 60.0)),
                PARAMETERS,
                BADR_PARAMETERS,
            )


class TestClaimantStatusTargets:
    def test_the_two_compositions_restore_the_published_one(self) -> None:
        targets = load_hmrc_cgt_asset_type_facts().non_residential_gains_shares()
        share = 0.34

        split = claimant_status_share_targets(targets, share)

        assert tuple(split) == CGT_CLAIMANT_STATUSES
        eligible = sum(targets[name] for name in CGT_BADR_ELIGIBLE_TYPES)
        for name in CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES:
            claimants = split["claimants"][name]
            if name in CGT_BADR_ELIGIBLE_TYPES:
                assert claimants == pytest.approx(targets[name] / eligible)
            else:
                assert claimants == 0.0
            assert share * claimants + (1 - share) * split["non_claimants"][
                name
            ] == pytest.approx(targets[name])
        assert sum(split["claimants"].values()) == pytest.approx(1.0)
        assert sum(split["non_claimants"].values()) == pytest.approx(1.0)

    def test_without_claimants_everyone_takes_the_published_composition(self) -> None:
        targets = load_hmrc_cgt_asset_type_facts().non_residential_gains_shares()

        split = claimant_status_share_targets(targets, 0.0)

        assert split["non_claimants"] == pytest.approx(dict(targets))

    def test_refuses_claimants_holding_more_than_the_eligible_types_share(
        self,
    ) -> None:
        targets = load_hmrc_cgt_asset_type_facts().non_residential_gains_shares()

        with pytest.raises(ValueError, match="negative share"):
            claimant_status_share_targets(targets, 0.8)
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            claimant_status_share_targets(targets, 1.0)


class TestTypeDiffusion:
    def test_realised_gains_track_the_fit_whatever_the_heaviest_rows_draw(
        self,
    ) -> None:
        """An independent draw lets a few heavy rows decide the composition;
        the walk places the largest gains first and every later row repays the
        balance, so the realised shares stay within a few of the largest stakes
        of the fitted ones."""

        rng = np.random.default_rng(11)
        rows = 400
        gains = np.exp(rng.normal(12.0, 2.5, rows))
        weights = rng.uniform(5.0, 60.0, rows)
        raw = rng.uniform(0.05, 1.0, (rows, 5))
        raw[::9, [0, 2]] = 0.0
        probabilities = raw / raw.sum(axis=1, keepdims=True)
        stakes = weights * gains
        order = np.lexsort((np.arange(rows), -gains))

        choice, balances = cgt_asset_type._diffuse_types(probabilities, stakes, order)

        # Nobody takes a type they may not hold.
        assert (probabilities[np.arange(rows), choice] > 0.0).all()
        expected = (stakes[:, None] * probabilities).sum(axis=0)
        realised = np.asarray([stakes[choice == index].sum() for index in range(5)])
        np.testing.assert_allclose(balances, expected - realised, rtol=1e-9, atol=1.0)
        assert np.abs(balances).max() <= 3.2 * stakes.max()
        again, _ = cgt_asset_type._diffuse_types(probabilities, stakes, order)
        assert (again == choice).all()


class TestAssignment:
    def test_flags_and_types_every_liable_gainer_and_nobody_else(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        split = _split(_frame(_synthetic_gains()), facts)

        result, summary = assign_uk_cgt_asset_types(
            split, facts, PARAMETERS, BADR_PARAMETERS
        )

        person = result.table("person")
        gains = person["capital_gains"].to_numpy(dtype=float)
        types = person[CGT_ASSET_TYPE_COLUMN].to_numpy()
        residential = person[CGT_RESIDENTIAL_GAINS_COLUMN].to_numpy()
        liable = gains > PARAMETERS.annual_exempt_amount
        assert set(types) <= set(CGT_ASSET_TYPE_DOMAIN)
        assert (types[gains <= 0] == CGT_ASSET_TYPE_NONE).all()
        assert (types[(gains > 0) & ~liable] == CGT_ASSET_TYPE_SUB_AEA).all()
        assert not np.isin(
            types[liable], [CGT_ASSET_TYPE_NONE, CGT_ASSET_TYPE_SUB_AEA]
        ).any()
        # A residential arm (the split's residential gain) is typed residential
        # and nobody else is.
        flagged = types == CGT_ASSET_TYPE_RESIDENTIAL
        assert (flagged == (residential > 0.0)).all()
        assert (residential[flagged] == gains[flagged]).all()
        # Untouched columns and weights, one conservation receipt.
        assert (
            residential
            == split.table("person")[CGT_RESIDENTIAL_GAINS_COLUMN].to_numpy()
        ).all()
        assert result.mass_log[-1].reason == UK_CGT_ASSET_TYPE_MASS_CONSERVATION_REASON
        assert result.mass_log[-1].old_total == result.mass_log[-1].new_total

        evidence = summary.evidence()
        assert evidence["stage"] == UK_CGT_ASSET_TYPE_STAGE_NAME
        residential_receipt = evidence["residential"]
        # The arms carry Table 8a at design weights: the identities the split
        # left, restated here by gain band.
        assert residential_receipt["source_stage"] == "cgt_residential_split"
        assert residential_receipt["achieved_count"] == pytest.approx(
            facts.residential_taxpayers_individuals_basis, rel=1e-6
        )
        assert residential_receipt["achieved_gains"] == pytest.approx(
            facts.residential_gains_individuals_basis, rel=1e-6
        )
        assert residential_receipt["count_relative_error"] < 1e-6
        assert residential_receipt["gains_relative_error"] < 1e-6
        bands = residential_receipt["bands"]
        assert len(bands) == 10
        assert sum(band["achieved_count"] for band in bands) == pytest.approx(
            residential_receipt["achieved_count"]
        )
        assert sum(band["achieved_gains"] for band in bands) == pytest.approx(
            residential_receipt["achieved_gains"]
        )
        assert sum(band["achieved_rows"] for band in bands) == int(flagged.sum())
        assert "count_bound" not in residential_receipt
        asset_types = evidence["asset_type"]
        shares = asset_types["achieved_gains_share"]
        assert sum(shares.values()) == pytest.approx(1.0)
        # The realisation tracks the fit: the composition lands on Table 7
        # overall and on each claimant status's own targets, to within a
        # couple of the largest stakes.
        targets = facts.non_residential_gains_shares()
        for name in CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES:
            assert shares[name] == pytest.approx(targets[name], abs=0.02)
        by_status = asset_types["composition_by_claimant_status"]
        assert tuple(by_status) == CGT_CLAIMANT_STATUSES
        for status in CGT_CLAIMANT_STATUSES:
            report = by_status[status]
            assert report["rows"] > 0
            tolerance = 3.2 * report["largest_stake"] / report["gains_mass"]
            for name in CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES:
                assert report["expected_gains_share"][name] == pytest.approx(
                    report["target_gains_share"][name], abs=1e-5
                )
                assert report["achieved_gains_share"][name] == pytest.approx(
                    report["target_gains_share"][name], abs=tolerance
                )
        ineligible = set(CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES) - set(
            CGT_BADR_ELIGIBLE_TYPES
        )
        for name in ineligible:
            assert by_status["claimants"]["target_gains_share"][name] == 0.0
            assert by_status["claimants"]["achieved_gains_share"][name] == 0.0
        assert evidence["value_counts"][CGT_ASSET_TYPE_RESIDENTIAL] == int(
            flagged.sum()
        )
        assert len(evidence["composition_by_band"]) == 10
        assert evidence["facts"]["resource_sha256"] == facts.resource_sha256
        # The residential flag is carried as weight by the split and the main
        # type is assigned by a deterministic walk: only the BADR draw seeds.
        assert evidence["seeds"] == {"badr_flag": 555}
        badr = evidence["badr"]
        assert set(badr["invariants"].values()) == {0}
        assert badr["totals"]["gains_target"] == pytest.approx(
            facts.table4_individuals_gains, rel=1e-9
        )
        claimant = person[CGT_BADR_GAINS_COLUMN].to_numpy() > 0
        assert set(types[claimant]) <= set(CGT_BADR_ELIGIBLE_TYPES)

    def test_is_deterministic_and_seed_sensitive(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        frame = _split(_frame(_synthetic_gains()), facts)

        first, _ = assign_uk_cgt_asset_types(frame, facts, PARAMETERS, BADR_PARAMETERS)
        second, _ = assign_uk_cgt_asset_types(frame, facts, PARAMETERS, BADR_PARAMETERS)
        other, _ = assign_uk_cgt_asset_types(
            frame, facts, PARAMETERS, BADR_PARAMETERS, badr_seed=999
        )

        assert uk_frame_content_identity(first) == uk_frame_content_identity(second)
        assert uk_frame_content_identity(first) != uk_frame_content_identity(other)

    def test_refuses_a_frame_that_cannot_hold_the_targets(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        frame = _frame([10_000.0, 20_000.0, 50_000.0], weights=[1.0, 1.0, 1.0])

        with pytest.raises(ValueError, match="not below the liable taxpayer mass"):
            _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)

    def test_refuses_a_frame_already_classified(self) -> None:
        facts = load_hmrc_cgt_asset_type_facts()
        frame = _frame(_synthetic_gains())
        classified, _ = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)

        with pytest.raises(ValueError, match="already carries"):
            assign_uk_cgt_asset_types(classified, facts, PARAMETERS, BADR_PARAMETERS)
        # Without the split's arms the stage has nothing to type residential.
        with pytest.raises(ValueError, match="run cgt_residential_split"):
            assign_uk_cgt_asset_types(frame, facts, PARAMETERS, BADR_PARAMETERS)


class TestKeyedTies:
    """The BADR walk and the main asset type walk order persons tied on gain
    by a uniform keyed on their own person_id, then by id, each under its own
    salt and the BADR seed (microcosm#931). Gains are plan amounts, so ties
    are not expected on the spine; these frames force them."""

    @staticmethod
    def _tied_frame() -> tuple[Frame, HMRCCGTAssetTypeFacts]:
        gains = _synthetic_gains()
        tied = np.flatnonzero((gains > 12_000.0) & (gains < 20_000.0))[:30]
        gains[tied] = 15_000.0
        weights = np.full(gains.size, 60.0)
        return _frame(gains, weights=weights), _synthetic_facts(gains, weights)

    @staticmethod
    def _recorded(monkeypatch, frame, facts, **kwargs):
        calls: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
        order = cgt_asset_type.keyed_tie_order

        def recording(primary, ids, *, seed, salt):
            result = order(primary, ids, seed=seed, salt=salt)
            calls.append((salt, seed, np.asarray(primary), np.asarray(ids), result))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(cgt_asset_type, "keyed_tie_order", recording)
            result, _ = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS, **kwargs)
        return result, calls

    def test_both_walks_break_gain_ties_on_their_own_keyed_uniforms(
        self, monkeypatch
    ) -> None:
        frame, facts = self._tied_frame()
        _, calls = self._recorded(monkeypatch, frame, facts)

        salts = {salt for salt, *_ in calls}
        assert salts == {
            "assign_badr_qualifying_gains:tie:2024",
            "assign_main_asset_type:tie:2024",
        }
        reordered = set()
        for salt, seed, primary, ids, result in calls:
            assert seed == 555
            uniforms = stable_identity_uniforms(ids, seed=seed, salt=salt)
            np.testing.assert_array_equal(result, np.lexsort((ids, uniforms, primary)))
            if not np.array_equal(result, np.lexsort((ids, primary))):
                reordered.add(salt)
        # Both walks met the forced tie and ordered it otherwise than by id.
        assert reordered == salts
        # And each walks the order it drew: handing one of them the id order
        # moves the tied persons' outcome, which a walk that drew the keyed
        # order and walked another would leave as it is.
        keyed = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)[0].table("person")
        tied = keyed["capital_gains"].to_numpy() == 15_000.0
        order = cgt_asset_type.keyed_tie_order
        for walked, column in (
            ("assign_badr_qualifying_gains:tie", CGT_BADR_GAINS_COLUMN),
            ("assign_main_asset_type:tie", CGT_ASSET_TYPE_COLUMN),
        ):

            def by_id_here(primary, ids, *, seed, salt, walked=walked):
                if salt.startswith(walked):
                    return np.lexsort((np.asarray(ids), np.asarray(primary, float)))
                return order(primary, ids, seed=seed, salt=salt)

            with monkeypatch.context() as patch:
                patch.setattr(cgt_asset_type, "keyed_tie_order", by_id_here)
                result, _ = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)
            by_id = result.table("person")
            np.testing.assert_array_equal(by_id["person_id"], keyed["person_id"])
            moved = by_id[column].to_numpy() != keyed[column].to_numpy()
            assert moved[tied].any(), walked
        _, reseeded = self._recorded(monkeypatch, frame, facts, badr_seed=999)
        assert {seed for _, seed, *_ in reseeded} == {999}
        declared = cgt_asset_type_operation_parameters()
        assert (
            "assign_badr_qualifying_gains:tie:<period>"
            in (declared["assign_badr_qualifying_gains"]["realization"])
        )
        main = declared["assign_main_asset_type"]["realization"]
        assert "assign_main_asset_type:tie:<period>" in main
        assert "no seed" not in main

    def test_distinct_gains_assign_as_the_id_order_did(self, monkeypatch) -> None:
        # The tie-break only reorders exact ties: on distinct gains both walks
        # run in the id order's sequence and the stage's output and evidence
        # are the same bit for bit.
        gains = _synthetic_gains()
        weights = np.full(gains.size, 60.0)
        facts = _synthetic_facts(gains, weights)
        frame = _frame(gains, weights=weights)
        keyed, keyed_summary = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)
        monkeypatch.setattr(
            cgt_asset_type,
            "keyed_tie_order",
            lambda primary, ids, **_: np.lexsort((np.asarray(ids), primary)),
        )
        by_id, by_id_summary = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)

        pd.testing.assert_frame_equal(keyed.table("person"), by_id.table("person"))
        assert keyed_summary.evidence() == by_id_summary.evidence()

    def test_tied_gains_do_not_depend_on_the_row_order(self) -> None:
        frame, facts = self._tied_frame()
        person = frame.table("person")
        order = np.random.default_rng(3).permutation(len(person))
        shuffled = uk_national_frame(
            person=person.iloc[order].reset_index(drop=True),
            benunit=frame.table("benunit"),
            household=frame.table("household"),
            time_period="2024",
            household_weights=frame.weights_for("household").values,
        )

        first, _ = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)
        second, _ = _assign(shuffled, facts, PARAMETERS, BADR_PARAMETERS)

        columns = [CGT_ASSET_TYPE_COLUMN, CGT_BADR_GAINS_COLUMN]
        pd.testing.assert_frame_equal(
            first.table("person").set_index("person_id").sort_index()[columns],
            second.table("person").set_index("person_id").sort_index()[columns],
        )


class TestStageContract:
    def test_manifest_operations_restate_the_reviewed_parameters(self) -> None:
        spec = load_country_spec("uk")
        assert spec.sources is not None
        stage = spec.sources.stage_map()[UK_CGT_ASSET_TYPE_STAGE_NAME]
        expected = cgt_asset_type_operation_parameters()

        assert [operation.kind for operation in stage.operations] == list(expected)
        for operation in stage.operations:
            assert dict(operation.parameters) == expected[operation.kind]
        assert tuple(stage.outputs) == (CGT_ASSET_TYPE_COLUMN, CGT_BADR_GAINS_COLUMN)
        assert "assign_residential_property_flag" not in expected
        roles = {artifact["role"]: artifact for artifact in stage.artifacts}
        assert roles["cgt_asset_type_facts"]["resource"] == HMRC_CGT_ASSET_TYPE_RESOURCE
        assert roles["cgt_asset_type_facts"]["runtime_sha256_required"] is True

    def test_transform_refuses_a_drifted_declaration(self) -> None:
        from dataclasses import replace

        spec = load_country_spec("uk")
        assert spec.sources is not None
        stage = spec.sources.stage_map()[UK_CGT_ASSET_TYPE_STAGE_NAME]
        drifted = replace(stage, operations=tuple(reversed(stage.operations)))

        with pytest.raises(ValueError, match="operation order drifted"):
            uk_cgt_asset_type_stage_transform(drifted)

    def test_transform_runs_from_the_resource_and_the_seam(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = load_country_spec("uk")
        assert spec.sources is not None
        stage = spec.sources.stage_map()[UK_CGT_ASSET_TYPE_STAGE_NAME]
        gains = _synthetic_gains(6_000)
        weights = np.full(gains.size, 300.0)
        # The frame holds a few thousand gainers, so the Table 4.1 bands are
        # sized to it; the vendored Table 8 and Table 7 rows drive the rest.
        vendored = load_hmrc_cgt_asset_type_facts()
        sized = _synthetic_facts(gains, weights)
        facts = dataclasses.replace(
            vendored,
            **{
                name: getattr(sized, name)
                for name in vendored.__dataclass_fields__
                if name.startswith("table4_")
            },
        )
        frame = _split(_frame(gains, weights=weights), facts)
        resolved: list[str] = []

        def load_facts():
            resolved.append("facts")
            return facts

        def load_parameters(period):
            assert period == "2024"
            resolved.append("parameters")
            return PARAMETERS

        monkeypatch.setattr(
            cgt_asset_type, "load_hmrc_cgt_asset_type_facts", load_facts
        )
        monkeypatch.setattr(cgt_asset_type, "uk_cgt_policy_parameters", load_parameters)

        def load_badr_parameters(period):
            assert period == "2024"
            resolved.append("badr_parameters")
            return BADR_PARAMETERS

        monkeypatch.setattr(
            cgt_asset_type, "uk_cgt_badr_parameters", load_badr_parameters
        )
        from_resource = uk_cgt_asset_type_stage_transform(stage)
        result_a = from_resource(frame)
        assert resolved == ["facts", "parameters", "badr_parameters"]

        seam = uk_cgt_asset_type_stage_transform(
            stage, facts=facts, parameters=PARAMETERS, badr_parameters=BADR_PARAMETERS
        )
        result_b = seam(frame)

        assert uk_frame_content_identity(result_a) == uk_frame_content_identity(
            result_b
        )
        assert from_resource.checkpoint_metadata() == seam.checkpoint_metadata()
        assert from_resource.checkpoint_metadata()["evidence"]["stage"] == (
            UK_CGT_ASSET_TYPE_STAGE_NAME
        )


def test_synthetic_facts_type_check_without_the_feed() -> None:
    """A synthetic facts object drives the stage without the vendored rows."""
    from microcosm.build.uk_runtime.cgt_asset_type import HMRCCGTTable7Type

    rows = tuple(
        HMRCCGTTable7Type(
            asset_type=name, category="financial", disposals=d, proceeds=3 * g, gains=g
        )
        for name, d, g in (
            ("listed_shares", 1_000_000.0, 5.0e9),
            ("unlisted_shares", 300_000.0, 33.0e9),
            ("other_financial_assets", 1_000_000.0, 16.0e9),
            ("agricultural_commercial_industrial_land_buildings", 13_000.0, 2.0e9),
            (CGT_ASSET_TYPE_RESIDENTIAL, 170_000.0, 10.0e9),
            ("other_non_financial_assets", 20_000.0, 3.0e9),
        )
    )
    gains = _synthetic_gains(3_000)
    table4 = _synthetic_facts(gains, np.full(3_000, 5.0))
    facts = HMRCCGTAssetTypeFacts(
        table8a_taxpayers_total=2_000.0,
        table8a_gains_total=60_000_000.0,
        table8a_disposals_total=2_200.0,
        table8a_tax_total=12_000_000.0,
        table8b_individuals_taxpayers=95.0,
        table8b_individuals_gains=95.0,
        table8b_all_taxpayers=100.0,
        table8b_all_gains=100.0,
        table7_types=rows,
        table7_total_gains=sum(row.gains for row in rows),
        table7_total_disposals=sum(row.disposals for row in rows),
        table4_bands=table4.table4_bands,
        table4_individuals_taxpayers=table4.table4_individuals_taxpayers,
        table4_individuals_gains=table4.table4_individuals_gains,
        table4_individuals_tax=0.0,
        table4_trusts_gains=0.0,
        table4_trusts_tax=0.0,
        table4_all_taxpayers=table4.table4_all_taxpayers,
        table4_all_gains=table4.table4_all_gains,
        table4_all_tax=0.0,
        resource="synthetic.json",
        resource_sha256="synthetic",
        source_commit="synthetic",
    )
    frame = _frame(gains, weights=np.full(3_000, 5.0))

    _, summary = _assign(frame, facts, PARAMETERS, BADR_PARAMETERS)

    assert summary.evidence()["residential"]["count_target_individuals_basis"] == (
        pytest.approx(1_900.0)
    )


# --- the stage shares the columns it leaves unchanged ------------------------

_SHARING_ROWS = 2_000
_SHARING_HOUSEHOLD_WEIGHT = 300.0


def _sharing_gains_and_weights() -> tuple[np.ndarray, np.ndarray]:
    gains = _synthetic_gains(_SHARING_ROWS)
    return gains, np.full(gains.size, _SHARING_HOUSEHOLD_WEIGHT)


def _sharing_facts() -> HMRCCGTAssetTypeFacts:
    return _synthetic_facts(*_sharing_gains_and_weights())


def _asset_type_frame() -> Frame:
    gains, weights = _sharing_gains_and_weights()
    split = _split(_frame(gains, weights=weights), _sharing_facts())
    return with_receipts(with_platform_independent_floats(split))


def _assign_asset_types(frame: Frame) -> Frame:
    result, _ = assign_uk_cgt_asset_types(
        frame, _sharing_facts(), PARAMETERS, BADR_PARAMETERS
    )
    return result


#: The function the stage calls, on the residential split's result. It adds
#: two person columns.
_SHARING_STEPS = {
    "cgt_asset_type.assign_uk_cgt_asset_types": SharingStep(
        run=_assign_asset_types,
        source=_asset_type_frame,
        digest="67b0c1e9417a5cb0cdd6177717373ac150c2fd42a4991e2f1a0c47ab28ad932b",
        written_entities=("person",),
    ),
}


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_shares_the_columns_it_leaves_unchanged(step_name) -> None:
    check_result_shares_unchanged_columns(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_leaves_its_input_unchanged_and_carries_its_receipts(step_name) -> None:
    check_input_unchanged_and_receipts_carried(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_adds_columns_to_a_table_of_many_blocks_without_a_warning(
    step_name,
) -> None:
    check_no_fragmentation_warning(_SHARING_STEPS[step_name])


@pytest.mark.parametrize("step_name", sorted(_SHARING_STEPS))
def test_step_result_has_the_recorded_contents(step_name) -> None:
    check_recorded_contents(step_name, _SHARING_STEPS[step_name])

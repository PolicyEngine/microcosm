"""ACA Marketplace FPL-band propensity and subsidy-depth diagnostics tests (#168/#232)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.aca_take_up import (
    _MIN_POSITIVE_PROPENSITY,
    CMS_ACA_OEP_2024_FPL_BANDS_SHA256,
    OFF_DOMAIN_BASE_RATE,
    OFF_DOMAIN_LT_100_BASE_RATE,
    US_ACA_ABOVE_400_FPL_BANDS,
    US_ACA_FPL_BANDS,
    US_ACA_FPL_UNKNOWN_BAND,
    US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS,
    _load_cms_aca_oep_2024_fpl_bands_cached,
    classify_aca_fpl_band,
    derive_us_aca_price_response_inputs,
    load_cms_aca_oep_2024_fpl_bands,
    load_cms_aca_oep_2024_unsubsidized_state_targets,
    us_aca_fpl_fill_propensity,
    us_aca_take_up_diagnostics,
    write_us_aca_take_up_diagnostics,
)


class TestCmsAcaOep2024FplBandsAsset:
    def test_loads_and_verifies_all_51_jurisdictions(self) -> None:
        table = load_cms_aca_oep_2024_fpl_bands()
        assert table["schema_version"] == 1
        assert table["country"] == "us"
        assert len(table["states"]) == 51
        assert table["national"]["qhp_consumers"] == 21_446_150
        assert table["national"]["aptc_consumers"] == 19_743_689

        nat_shares = table["national"]["fpl_band_shares_of_known_fpl"]
        assert tuple(nat_shares) == US_ACA_FPL_BANDS
        assert sum(nat_shares.values()) == pytest.approx(1.0, abs=1e-12)
        assert nat_shares["100_150"] == pytest.approx(9_407_463 / 20_589_937, rel=1e-12)
        above_400_share = sum(nat_shares[b] for b in US_ACA_ABOVE_400_FPL_BANDS)
        assert above_400_share == pytest.approx(1_499_924 / 20_589_937, rel=1e-12)

        for state_fips, state in table["states"].items():
            assert len(state_fips) == 2 and state_fips.isdigit()
            band_sum = sum(state["fpl_band_consumers"].values())
            assert band_sum == state["known_fpl_consumers"]
            assert (
                band_sum + state["other_unknown_fpl_consumers"]
                == state["qhp_consumers"]
            )
            assert sum(state["fpl_band_shares_of_known_fpl"].values()) == pytest.approx(
                1.0, abs=1e-12
            )

    def test_refuses_tampered_digest(self, monkeypatch) -> None:
        _load_cms_aca_oep_2024_fpl_bands_cached.cache_clear()
        monkeypatch.setattr(
            "microcosm.build.us_runtime.aca_take_up.CMS_ACA_OEP_2024_FPL_BANDS_SHA256",
            "0" * 64,
        )
        try:
            with pytest.raises(RuntimeError, match="digest mismatch"):
                load_cms_aca_oep_2024_fpl_bands()
        finally:
            _load_cms_aca_oep_2024_fpl_bands_cached.cache_clear()
        assert len(CMS_ACA_OEP_2024_FPL_BANDS_SHA256) == 64

    def test_loaded_table_and_diagnostic_metadata_are_isolated_from_mutation(
        self,
    ) -> None:
        first = load_cms_aca_oep_2024_fpl_bands()
        original_table = first["source"]["table"]
        first["source"]["table"] = "MUTATED"
        first["states"]["06"]["qhp_consumers"] = -1
        first["caveats"].append("MUTATED")

        second = load_cms_aca_oep_2024_fpl_bands()
        assert second["source"]["table"] == original_table
        assert second["states"]["06"]["qhp_consumers"] > 0
        assert "MUTATED" not in second["caveats"]

        assigned = pd.DataFrame(
            {
                "state_fips": ["06"],
                "is_aca_ptc_eligible": [True],
                "takes_up_aca_if_eligible": [True],
                "tax_unit_weight": [10.0],
                "household_weight": [10.0],
                "assigned_aca_ptc": [2_000.0],
                "aca_fpl_band": ["100_150"],
            }
        )
        diag = us_aca_take_up_diagnostics(assigned)
        diag["cms_oep_2024_source"]["table"] = "MUTATED_DIAG"
        diag["cms_oep_2024_caveats"].append("MUTATED_DIAG")
        third = load_cms_aca_oep_2024_fpl_bands()
        assert third["source"]["table"] == original_table
        assert "MUTATED_DIAG" not in third["caveats"]


class TestClassifyAcaFplBand:
    def test_exact_cms_boundaries_and_unknowns(self) -> None:
        fractions = [
            0.0,
            0.99,
            1.00,
            1.50,
            1.51,
            2.00,
            2.01,
            2.50,
            2.51,
            3.00,
            3.01,
            4.00,
            4.01,
            5.00,
            5.01,
            -0.1,
            np.nan,
            np.inf,
            -np.inf,
        ]
        expected = [
            "lt_100",
            "lt_100",
            "100_150",
            "100_150",
            "150_200",
            "150_200",
            "200_250",
            "200_250",
            "250_300",
            "250_300",
            "300_400",
            "300_400",
            "400_500",
            "400_500",
            "gt_500",
            US_ACA_FPL_UNKNOWN_BAND,
            US_ACA_FPL_UNKNOWN_BAND,
            US_ACA_FPL_UNKNOWN_BAND,
            US_ACA_FPL_UNKNOWN_BAND,
        ]
        assert classify_aca_fpl_band(fractions).tolist() == expected


class TestAcaFplFillPropensity:
    def test_weighted_average_propensity_is_unity_and_matches_cms_ratio(self) -> None:
        # One state ("06", CA) with positive eligible weight in all 8 bands.
        table = load_cms_aca_oep_2024_fpl_bands()
        ca_shares = table["states"]["06"]["fpl_band_shares_of_known_fpl"]
        weights = np.array([10.0, 20.0, 40.0, 50.0, 60.0, 80.0, 70.0, 70.0])
        tax_unit = pd.DataFrame(
            {
                "state_fips": ["06"] * len(US_ACA_FPL_BANDS),
                "aca_fpl_band": list(US_ACA_FPL_BANDS),
                "is_aca_ptc_eligible": [True] * len(US_ACA_FPL_BANDS),
                "tax_unit_weight": weights,
            }
        )
        propensity, record = us_aca_fpl_fill_propensity(tax_unit)
        eligible_shares = weights / weights.sum()
        expected = np.array(
            [
                ca_shares[b] / s
                for b, s in zip(US_ACA_FPL_BANDS, eligible_shares, strict=True)
            ]
        )
        np.testing.assert_allclose(propensity, expected, rtol=1e-12)
        assert float(np.sum(eligible_shares * propensity)) == pytest.approx(
            1.0, abs=1e-12
        )
        assert record["states"]["06"]["share_source"] == "state_cms_oep_2024"
        assert record["states"]["06"]["supported_cms_share"] == pytest.approx(
            1.0, abs=1e-12
        )

    def test_renormalizes_supported_bands_to_unity_and_handles_extreme_weights(
        self,
    ) -> None:
        # Only a single populated band in CA ("06") must still yield unity
        # propensity (not CA's raw 0.164322 share) so unsaturated draws do not
        # systematically undershoot the state fill rate.
        single_band = pd.DataFrame(
            {
                "state_fips": ["06", "06"],
                "aca_fpl_band": ["100_150", "100_150"],
                "is_aca_ptc_eligible": [True, True],
                "tax_unit_weight": [1e308, 1e308],
            }
        )
        propensity, record = us_aca_fpl_fill_propensity(single_band)
        assert np.isfinite(propensity).all()
        np.testing.assert_allclose(propensity, [1.0, 1.0], rtol=1e-12)
        assert record["states"]["06"]["supported_cms_share"] == pytest.approx(
            load_cms_aca_oep_2024_fpl_bands()["states"]["06"][
                "fpl_band_shares_of_known_fpl"
            ]["100_150"],
            rel=1e-12,
        )
        assert record["states"]["06"]["known_fpl_eligible_weight"] is None
        # Strict JSON serialization remains safe even when raw float64 sum overflows.
        json.dumps(record, allow_nan=False)

        # Two populated bands in CA ("100_150" and "400_500") renormalize to
        # weighted mean 1.0 while preserving their exact CMS share ratio.
        two_bands = pd.DataFrame(
            {
                "state_fips": ["06", "06"],
                "aca_fpl_band": ["100_150", "400_500"],
                "is_aca_ptc_eligible": [True, True],
                "tax_unit_weight": [25.0, 75.0],
            }
        )
        two_prop, two_rec = us_aca_fpl_fill_propensity(two_bands)
        ca_shares = load_cms_aca_oep_2024_fpl_bands()["states"]["06"][
            "fpl_band_shares_of_known_fpl"
        ]
        assert float(np.average(two_prop, weights=[25.0, 75.0])) == pytest.approx(
            1.0, abs=1e-12
        )
        assert (two_prop[0] / two_prop[1]) == pytest.approx(
            (ca_shares["100_150"] / 0.25) / (ca_shares["400_500"] / 0.75),
            rel=1e-12,
        )
        assert two_rec["states"]["06"]["supported_cms_share"] == pytest.approx(
            ca_shares["100_150"] + ca_shares["400_500"], rel=1e-12
        )

    def test_propensity_ordering_concentrates_take_up_below_400_fpl(self) -> None:
        # Reproduce the #168 eligible mix in FL ("12"): small 100-150% eligible
        # pool (40 units) vs huge >400% eligible pool (200 units), with total
        # target = 160 units. Under uniform draw, >400% FPL gets ~42% of takers;
        # under CMS FPL-band propensity ordering, 100-150% saturates at 100% and
        # >400% FPL drops sharply.
        rng = np.random.default_rng(168)
        band_counts = [
            ("100_150", 40),
            ("150_200", 80),
            ("200_250", 80),
            ("250_300", 80),
            ("300_400", 80),
            ("400_500", 100),
            ("gt_500", 100),
        ]
        bands = [b for b, n in band_counts for _ in range(n)]
        n_total = len(bands)
        draws = rng.random(n_total)
        tax_unit = pd.DataFrame(
            {
                "state_fips": ["12"] * n_total,
                "aca_fpl_band": bands,
                "is_aca_ptc_eligible": [True] * n_total,
                "tax_unit_weight": np.ones(n_total),
                "household_weight": np.ones(n_total),
                "assigned_aca_ptc": np.full(n_total, 5_000.0),
            }
        )
        propensity, _ = us_aca_fpl_fill_propensity(tax_unit)
        target_takers = 160

        uniform_idx = np.argsort(draws)[:target_takers]
        propensity_idx = np.argsort(draws / propensity)[:target_takers]

        uniform_bands = pd.Series([bands[i] for i in uniform_idx])
        prop_bands = pd.Series([bands[i] for i in propensity_idx])

        # Uniform selection leaves 100-150% below 50% take-up and >400% >30% share.
        assert (uniform_bands == "100_150").sum() < 25
        assert uniform_bands.isin(US_ACA_ABOVE_400_FPL_BANDS).mean() > 0.25

        # Propensity selection saturates 100-150% completely and slashes >400% share.
        assert (prop_bands == "100_150").sum() == 40
        prop_above_400 = prop_bands.isin(US_ACA_ABOVE_400_FPL_BANDS).mean()
        uniform_above_400 = uniform_bands.isin(US_ACA_ABOVE_400_FPL_BANDS).mean()
        assert prop_above_400 < 0.10
        assert prop_above_400 < 0.35 * uniform_above_400

    def test_handles_unknown_state_unknown_band_ineligible_and_zero_cms_band(
        self,
    ) -> None:
        custom_table = {
            "source": {"table": "fixture", "archive_sha256": "abc"},
            "national": {
                "fpl_band_shares_of_known_fpl": {
                    **{b: 0.0 for b in US_ACA_FPL_BANDS},
                    "100_150": 1.0,
                }
            },
            "states": {},
        }
        tax_unit = pd.DataFrame(
            {
                "state_fips": ["99", "99", "99", "99"],
                "aca_fpl_band": [
                    "100_150",
                    "gt_500",
                    US_ACA_FPL_UNKNOWN_BAND,
                    "100_150",
                ],
                "is_aca_ptc_eligible": [True, True, True, False],
                "tax_unit_weight": [10.0, 10.0, 10.0, 10.0],
            }
        )
        propensity, record = us_aca_fpl_fill_propensity(
            tax_unit, fpl_bands_table=custom_table
        )
        assert (
            record["states"]["99"]["share_source"] == "national_cms_oep_2024_fallback"
        )
        assert propensity[0] == pytest.approx(2.0)
        assert propensity[1] == pytest.approx(_MIN_POSITIVE_PROPENSITY)
        assert propensity[2] == pytest.approx(1.0)
        assert propensity[3] == pytest.approx(1.0)

    def test_anchor_adjustment_supports_count_and_n_target_headers_and_subnormals(
        self,
    ) -> None:
        custom_table = {
            "source": {"table": "fixture", "archive_sha256": "abc"},
            "national": {
                "fpl_band_shares_of_known_fpl": {
                    **{b: 0.0 for b in US_ACA_FPL_BANDS},
                    "100_150": 0.5,
                    "150_200": 0.5,
                }
            },
            "states": {},
        }
        tax_unit = pd.DataFrame(
            {
                "state_fips": ["06", "06", "06"],
                "aca_fpl_band": ["100_150", "100_150", "150_200"],
                "is_aca_ptc_eligible": [True, True, True],
                "tax_unit_weight": [60.0, 20.0, 20.0],
                "anchor": [True, False, False],
            }
        )
        ref_prop, ref_rec = us_aca_fpl_fill_propensity(
            tax_unit,
            anchor_column="anchor",
            state_targets=pd.DataFrame({"state_fips": ["06"], "target": [100.0]}),
            fpl_bands_table=custom_table,
        )
        assert ref_rec["states"]["06"]["anchor_adjusted"] is True
        for header in ("value", "count", "n"):
            prop, rec = us_aca_fpl_fill_propensity(
                tax_unit,
                anchor_column="anchor",
                state_targets=pd.DataFrame({"state_fips": ["06"], header: [100.0]}),
                fpl_bands_table=custom_table,
            )
            assert rec["states"]["06"]["anchor_adjusted"] is True
            np.testing.assert_allclose(prop, ref_prop)

        # Header precedence matches source_runtime._TARGET_VALUE_COLUMNS:
        # value takes precedence over count when both columns exist.
        dual_header_targets = pd.DataFrame(
            {"state_fips": ["06"], "value": [100.0], "count": [500.0]}
        )
        dual_prop, _ = us_aca_fpl_fill_propensity(
            tax_unit,
            anchor_column="anchor",
            state_targets=dual_header_targets,
            fpl_bands_table=custom_table,
        )
        np.testing.assert_allclose(dual_prop, ref_prop)

        # Equal-subnormal AND mixed-scale subnormal weights ([1.0, 1.0, 5e-324])
        # must never overflow or raise ZeroDivisionError.
        for extreme_weights in (
            [1e-320, 1e-320, 1e-320],
            [1.0, 1.0, 5e-324],
        ):
            subnormal = tax_unit.assign(tax_unit_weight=extreme_weights)
            sub_prop, sub_rec = us_aca_fpl_fill_propensity(
                subnormal,
                anchor_column="anchor",
                state_targets=pd.DataFrame({"state_fips": ["06"], "target": [100.0]}),
                fpl_bands_table=custom_table,
            )
            assert np.isfinite(sub_prop).all()
            assert (sub_prop > 0.0).all()
            assert np.isfinite(0.5 / sub_prop).all()
            json.dumps(sub_rec, allow_nan=False)
            unanchored_prop, _ = us_aca_fpl_fill_propensity(
                subnormal,
                fpl_bands_table=custom_table,
            )
            assert np.isfinite(unanchored_prop).all()
            assert (unanchored_prop > 0.0).all()

    def test_validation_refusals(self) -> None:
        with pytest.raises(ValueError, match="requires tax_unit column"):
            us_aca_fpl_fill_propensity(pd.DataFrame({"state_fips": ["06"]}))
        with pytest.raises(ValueError, match="finite non-negative"):
            us_aca_fpl_fill_propensity(
                pd.DataFrame(
                    {
                        "state_fips": ["06"],
                        "aca_fpl_band": ["100_150"],
                        "is_aca_ptc_eligible": [True],
                        "tax_unit_weight": [-1.0],
                    }
                )
            )


class TestAcaTakeUpDiagnostics:
    def test_reports_composition_fpl_bands_anchors_and_strict_json(
        self, tmp_path: Path
    ) -> None:
        assigned = pd.DataFrame(
            {
                "state_fips": ["06", "06", "48"],
                "is_aca_ptc_eligible": [True, True, True],
                "takes_up_aca_if_eligible": [True, True, False],
                "tax_unit_weight": [300.0, 200.0, 400.0],
                "household_weight": [100.0, 100.0, 200.0],
                "assigned_aca_ptc": [8_000.0, 4_000.0, 6_000.0],
                "aca_magi_fraction": [1.25, 4.50, 1.40],
                "reported_has_subsidized_marketplace_health_coverage_at_interview": [
                    True,
                    False,
                    False,
                ],
            }
        )
        targets = pd.DataFrame({"state_fips": ["06", "48"], "target": [500.0, 300.0]})
        payload = us_aca_take_up_diagnostics(assigned, state_targets=targets)

        nat = payload["national"]
        assert nat["eligible_people"] == pytest.approx(900.0)
        assert nat["taker_people"] == pytest.approx(500.0)
        assert nat["taker_tax_units"] == pytest.approx(200.0)
        assert nat["aptc_people_per_taker_tax_unit"] == pytest.approx(2.5)
        assert nat["anchored_eligible_people"] == pytest.approx(300.0)
        assert nat["anchored_eligible_tax_units"] == pytest.approx(100.0)
        assert nat["assigned_aca_ptc_total"] == pytest.approx(1_200_000.0)
        assert nat["potential_aca_ptc_total"] == pytest.approx(2_400_000.0)
        assert nat["target_aptc_people"] == pytest.approx(800.0)
        assert nat["cms_oep_2024"]["aptc_consumers"] == 19_743_689

        bands = nat["fpl_bands"]
        assert bands["100_150"]["taker_people"] == pytest.approx(300.0)
        assert bands["100_150"]["taker_share_of_known_fpl"] == pytest.approx(0.6)
        assert bands["above_400_fpl"]["taker_people"] == pytest.approx(200.0)
        assert bands["above_400_fpl"]["taker_share_of_known_fpl"] == pytest.approx(0.4)
        assert bands["above_400_fpl"]["share_gap_pp"] > 30.0

        written = write_us_aca_take_up_diagnostics(
            payload, tmp_path / "us_aca_take_up.json"
        )
        reloaded = json.loads(written.read_text())
        assert reloaded["national"]["aptc_people_per_taker_tax_unit"] == pytest.approx(
            2.5
        )
        assert len(reloaded["states"]) == 2
        assert len(reloaded["cms_oep_2024_caveats"]) >= 2

    def test_normalizes_missing_unexpected_bands_filters_zero_ptc_and_keeps_target_only_states(
        self,
    ) -> None:
        assigned = pd.DataFrame(
            {
                "state_fips": ["06", "06", "06", "06"],
                "is_aca_ptc_eligible": [True, True, True, True],
                "takes_up_aca_if_eligible": [True, True, True, True],
                "tax_unit_weight": [6.0, 4.0, 5.0, 40.0],
                "household_weight": [6.0, 4.0, 5.0, 10.0],
                # Row 3 has zero potential PTC and must be excluded from
                # positive-PTC eligibility and composition metrics.
                "assigned_aca_ptc": [5_000.0, 3_000.0, 2_000.0, 0.0],
                # Preclassified bands include valid, missing (None/NaN), and
                # unexpected strings; missing/unexpected must map to "unknown".
                "aca_fpl_band": ["100_150", None, "unexpected_label", "gt_500"],
            }
        )
        targets = pd.DataFrame({"state_fips": ["06", "48"], "target": [500.0, 1_000.0]})
        payload = us_aca_take_up_diagnostics(assigned, state_targets=targets)

        nat = payload["national"]
        # Zero-PTC row excluded: 6 + 4 + 5 = 15 people across 15 tax units -> 1.0 ratio.
        assert nat["eligible_people"] == pytest.approx(15.0)
        assert nat["taker_people"] == pytest.approx(15.0)
        assert nat["taker_tax_units"] == pytest.approx(15.0)
        assert nat["aptc_people_per_taker_tax_unit"] == pytest.approx(1.0)
        assert nat["target_aptc_people"] == pytest.approx(1_500.0)

        # Band rows partition all 15 positive-PTC taker people with no drops.
        band_sum = sum(
            nat["fpl_bands"][b]["taker_people"]
            for b in (*US_ACA_FPL_BANDS, US_ACA_FPL_UNKNOWN_BAND)
        )
        assert band_sum == pytest.approx(15.0)
        assert nat["fpl_bands"]["100_150"]["taker_people"] == pytest.approx(6.0)
        assert nat["fpl_bands"][US_ACA_FPL_UNKNOWN_BAND][
            "taker_people"
        ] == pytest.approx(9.0)
        assert nat["fpl_bands"]["gt_500"]["taker_people"] == pytest.approx(0.0)

        # Target-only state ("48") appears with zero modeled support and full target.
        by_state = {row["state_fips"]: row for row in payload["states"]}
        assert set(by_state) == {"06", "48"}
        assert by_state["06"]["target_aptc_people"] == pytest.approx(500.0)
        assert by_state["48"]["target_aptc_people"] == pytest.approx(1_000.0)
        assert by_state["48"]["eligible_people"] == pytest.approx(0.0)
        assert by_state["48"]["taker_people"] == pytest.approx(0.0)
        assert by_state["48"]["aptc_people_per_taker_tax_unit"] is None
        assert by_state["48"]["cms_oep_2024"]["aptc_consumers"] > 0

    def test_anchor_adjusted_propensity_hits_target_fpl_mix_and_handles_saturation(
        self,
    ) -> None:
        """P2-2 regression: subtracting preserved NOW_MRKS == 1 anchor mass from
        per-band CMS targets before computing unanchored fill propensities hits
        the 50/50 target split in expectation and demotes saturated bands."""
        synthetic_table = {
            "source": {"table": "synthetic", "archive_sha256": "0" * 64},
            "national": {
                "fpl_band_shares_of_known_fpl": {
                    b: (0.5 if b in {"100_150", "150_200"} else 0.0)
                    for b in US_ACA_FPL_BANDS
                }
            },
            "states": {
                "01": {
                    "fpl_band_shares_of_known_fpl": {
                        b: (0.5 if b in {"100_150", "150_200"} else 0.0)
                        for b in US_ACA_FPL_BANDS
                    }
                }
            },
        }
        # Two equally supported bands (100 each), 50/50 CMS mix, target=100,
        # 40 anchors in 100_150 (60 unanchored) and 0 anchors in 150_200 (100 unanchored):
        # desired = (50, 50), residual = (10, 50), residual shares = (1/6, 5/6),
        # unanchored shares = (60/160, 100/160) -> propensities = (4/9, 4/3).
        df = pd.DataFrame(
            {
                "state_fips": ["01", "01", "01"],
                "aca_fpl_band": ["100_150", "100_150", "150_200"],
                "is_aca_ptc_eligible": [True, True, True],
                "tax_unit_weight": [40.0, 60.0, 100.0],
                "reported_has_subsidized_marketplace_health_coverage_at_interview": [
                    True,
                    False,
                    False,
                ],
            }
        )
        targets = pd.DataFrame({"state_fips": ["01"], "target": [100.0]})
        prop, rec = us_aca_fpl_fill_propensity(
            df,
            fpl_bands_table=synthetic_table,
            anchor_column="reported_has_subsidized_marketplace_health_coverage_at_interview",
            state_targets=targets,
        )
        assert rec["states"]["01"]["anchor_adjusted"] is True
        assert prop[0] == pytest.approx(1.0)
        assert prop[1] == pytest.approx(4.0 / 9.0)
        assert prop[2] == pytest.approx(4.0 / 3.0)

        # Saturated band case: 60 anchors in 100_150 already exceed desired 50.
        # Unanchored 100_150 units must sort strictly last (_MIN_POSITIVE_PROPENSITY).
        sat_df = df.copy()
        sat_df["tax_unit_weight"] = [60.0, 40.0, 100.0]
        sat_prop, sat_rec = us_aca_fpl_fill_propensity(
            sat_df,
            fpl_bands_table=synthetic_table,
            anchor_column="reported_has_subsidized_marketplace_health_coverage_at_interview",
            state_targets=targets,
        )
        assert sat_rec["states"]["01"]["anchor_adjusted"] is True
        assert sat_prop[1] == pytest.approx(1e-6)
        assert sat_prop[2] > 1.0


class TestBuildCmsAcaOepFplBandsScript:
    def test_generator_parsers_and_sha256_refusal(self, tmp_path: Path) -> None:
        import importlib.util

        from test_support.paths import paths_for

        script_path = (
            paths_for("microcosm-build").repository
            / "tools"
            / "build_us_cms_aca_oep_fpl_bands.py"
        )
        spec = importlib.util.spec_from_file_location(
            "build_us_cms_aca_oep_fpl_bands", script_path
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        assert module._parse_int("9,407,463", label="test") == 9_407_463
        with pytest.raises(ValueError, match="non-negative integer"):
            module._parse_int("*", label="test")
        assert module._parse_dollar("$527.64", label="test") == pytest.approx(527.64)
        with pytest.raises(ValueError, match="non-negative dollar"):
            module._parse_dollar("-1.0", label="test")

        bad_zip = tmp_path / "bad.zip"
        bad_zip.write_bytes(b"not the pinned cms archive")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            module.build_cms_aca_oep_2024_fpl_bands_payload(bad_zip)


class TestCmsAcaOep2024UnsubsidizedTargets:
    def test_state_targets_sum_to_national_qhp_minus_aptc(self) -> None:
        table = load_cms_aca_oep_2024_fpl_bands()
        targets = load_cms_aca_oep_2024_unsubsidized_state_targets()
        assert len(targets) == 51
        assert list(targets.columns) == ["state_fips", "target"]
        assert int(targets["target"].sum()) == 1_702_461
        assert (
            int(targets["target"].sum())
            == table["national"]["qhp_consumers"] - table["national"]["aptc_consumers"]
        )
        by_state = targets.set_index("state_fips")["target"].to_dict()
        for fips, state in table["states"].items():
            assert by_state[fips] == float(
                state["qhp_consumers"] - state["aptc_consumers"]
            )


class TestDeriveUsAcaPriceResponseInputs:
    def test_exact_2024_identity_partitions_and_fallback(self) -> None:
        # 12 rows in CA 100_150 (>=10 rows -> cell rate = 9/12 = 0.75:
        # 3 anchored takers, 6 unanchored takers, 3 non-takers),
        # 2 rows in WY 100_150 (<10 rows -> national band fallback = 10/14),
        # 2 off-domain >=100% rows (1 unsub buyer, 1 non-buyer -> p_ref = 0.06),
        # 1 off-domain <100% row (non-buyer -> p_ref = 0.02).
        n_ca = 12
        df = pd.DataFrame(
            {
                "tax_unit_id": np.arange(1, n_ca + 6, dtype=np.int64),
                "state_fips": ["06"] * n_ca + ["56", "56", "06", "06", "06"],
                "aca_fpl_band": ["100_150"] * (n_ca + 2)
                + ["gt_500", "gt_500", "lt_100"],
                "is_aca_ptc_eligible": [True] * (n_ca + 2) + [False, False, False],
                "takes_up_aca_if_eligible": (
                    [True] * 9 + [False] * 3 + [True, False, False, False, False]
                ),
                "takes_up_unsubsidized_aca_marketplace": (
                    [False] * (n_ca + 2) + [True, False, False]
                ),
                "reported_has_subsidized_marketplace_health_coverage_at_interview": (
                    [True] * 3 + [False] * (n_ca - 3 + 5)
                ),
                "reported_has_unsubsidized_marketplace_health_coverage_at_interview": (
                    [False] * (n_ca + 2) + [True, False, False]
                ),
                "tax_unit_weight": [10.0] * (n_ca + 2) + [0.0, 0.0, 0.0],
                "aca_unsubsidized_person_weight": [0.0] * (n_ca + 2)
                + [10.0, 10.0, 10.0],
                "stable_tax_unit_draw": np.linspace(0.05, 0.95, n_ca + 5),
                "aca_fill_draw": np.linspace(0.05, 0.95, n_ca + 5),
                "aca_ptc_slcsp": [6_000.0] * (n_ca + 5),
                "assigned_aca_ptc": [4_800.0] * (n_ca + 2) + [0.0, 0.0, 0.0],
                "aca_magi": [20_000.0] * (n_ca + 2) + [100_000.0, 100_000.0, 10_000.0],
                "aca_fpg": [15_060.0] * (n_ca + 5),
            }
        )
        out = derive_us_aca_price_response_inputs(df)

        for col in US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS:
            assert out[col].dtype == np.float32
            assert np.isfinite(out[col].to_numpy()).all()

        # Monotonicity: unsub buyer (index n_ca + 2) becomes True on takes_up_aca_if_eligible.
        assert bool(out.loc[n_ca + 2, "takes_up_aca_if_eligible"]) is True
        assert bool(out.loc[n_ca + 3, "takes_up_aca_if_eligible"]) is False

        # Exact float32 decision-boundary identity on 100% of rows.
        draw = out["aca_take_up_draw"].to_numpy(dtype=np.float32)
        p_ref = out["aca_take_up_reference_probability"].to_numpy(dtype=np.float32)
        expected_take_up = out["takes_up_aca_if_eligible"].to_numpy(dtype=bool)
        assert ((draw >= 0.0) & (draw < 1.0)).all()
        assert np.array_equal(draw < p_ref, expected_take_up)

        # Anchored takers hold 3 of the CA cell's 9 equal taker weights, so they
        # lie strictly below p_ref / 3 and the others in [p_ref / 3, p_ref).
        assert p_ref[0] == pytest.approx(0.75, abs=1e-6)
        split = np.float32(np.float32(1.0 / 3.0) * p_ref[0])
        assert (draw[:3] < split).all()
        assert ((draw[3:9] >= split) & (draw[3:9] < p_ref[3:9])).all()
        assert (draw[9:12] >= p_ref[9:12]).all()

        # Small WY cell (<10 rows) falls back to national 100_150 rate (10/14).
        assert p_ref[n_ca] == pytest.approx(10.0 / 14.0, abs=1e-6)
        assert p_ref[n_ca + 1] == pytest.approx(10.0 / 14.0, abs=1e-6)

        # Off-domain rates & co-shares.
        assert OFF_DOMAIN_BASE_RATE == pytest.approx(0.06)
        assert OFF_DOMAIN_LT_100_BASE_RATE == pytest.approx(0.02)
        assert p_ref[n_ca + 2] == pytest.approx(OFF_DOMAIN_BASE_RATE, abs=1e-6)
        assert p_ref[n_ca + 3] == pytest.approx(OFF_DOMAIN_BASE_RATE, abs=1e-6)
        assert p_ref[n_ca + 4] == pytest.approx(OFF_DOMAIN_LT_100_BASE_RATE, abs=1e-6)
        # On-domain net prem = 1200, magi = 20000 -> s_ref = 0.06, f_ref = 0.20.
        assert out.loc[0, "aca_take_up_reference_net_premium_share"] == pytest.approx(
            1_200.0 / 20_000.0, abs=1e-6
        )
        assert out.loc[0, "aca_take_up_reference_coshare"] == pytest.approx(
            0.20, abs=1e-6
        )
        # Off-domain <100% magi < fpg uses fpg floor (15060).
        assert out.loc[
            n_ca + 4, "aca_take_up_reference_net_premium_share"
        ] == pytest.approx(6_000.0 / 15_060.0, abs=1e-6)
        assert out.loc[n_ca + 4, "aca_take_up_reference_coshare"] == pytest.approx(
            1.0, abs=1e-6
        )

    @pytest.mark.parametrize("on_domain", [True, False])
    @pytest.mark.parametrize("anchored_share", [0.3, 0.8])
    def test_exit_share_follows_the_price_response_for_any_anchored_share(
        self, on_domain: bool, anchored_share: float
    ) -> None:
        # effective_takes_up_aca drops a taker when draw >= p_ref * exp(-dq), so
        # a group's takers must draw uniformly on [0, p_ref) for a share
        # 1 - exp(-dq) of them to exit. A fixed split at 0.5 * p_ref gave
        # 2 * (1 - a) * (1 - exp(-dq)) for dq up to ln 2 (microcosm#1985).
        n_take, n_non = 1_000, 250
        n = n_take + n_non
        takes = np.r_[np.ones(n_take, dtype=bool), np.zeros(n_non, dtype=bool)]
        anchored = np.arange(n) < round(anchored_share * n_take)
        none = np.zeros(n, dtype=bool)
        rng = np.random.default_rng(20261210)
        df = pd.DataFrame(
            {
                "tax_unit_id": np.arange(1, n + 1, dtype=np.int64),
                "state_fips": ["06"] * n,
                "aca_fpl_band": ["100_150" if on_domain else "gt_500"] * n,
                "is_aca_ptc_eligible": [on_domain] * n,
                "takes_up_aca_if_eligible": takes if on_domain else none,
                "takes_up_unsubsidized_aca_marketplace": none if on_domain else takes,
                "reported_has_subsidized_marketplace_health_coverage_at_interview": (
                    anchored if on_domain else none
                ),
                "reported_has_unsubsidized_marketplace_health_coverage_at_interview": (
                    none if on_domain else anchored
                ),
                "tax_unit_weight": np.full(n, 10.0),
                "aca_unsubsidized_person_weight": np.full(n, 10.0),
                "stable_tax_unit_draw": rng.random(n),
                "aca_fill_draw": rng.random(n),
                "aca_ptc_slcsp": np.full(n, 6_000.0),
                "assigned_aca_ptc": np.full(n, 4_800.0 if on_domain else 0.0),
                "aca_magi": np.full(n, 20_000.0),
                "aca_fpg": np.full(n, 15_060.0),
            }
        )
        out = derive_us_aca_price_response_inputs(df)
        draw = out["aca_take_up_draw"].to_numpy(dtype=np.float64)[:n_take]
        p_ref = out["aca_take_up_reference_probability"].to_numpy(dtype=np.float64)
        for dq in (0.05, 0.3, 1.0):
            exits = float((draw >= p_ref[:n_take] * np.exp(-dq)).mean())
            # Equal weights put the ranks 1 / n_take apart.
            assert exits == pytest.approx(1.0 - np.exp(-dq), abs=2.0 / n_take), dq
        # Anchored takers never exit before unanchored ones.
        assert draw[anchored[:n_take]].max() < draw[~anchored[:n_take]].min()

    def test_exit_share_holds_at_a_low_reference_probability(self) -> None:
        # A cell's takers hold 1,000 of 5,000,000 weight, so p_ref = 2e-4, and
        # none is anchored, so a = 0. The absolute 1e-5 guard below p_ref kept
        # every draw under 0.95 * p_ref, so no taker exited at dq = 0.05 under
        # either earlier layout; the guard is now 1e-5 of p_ref
        # (microcosm#1985).
        n_take, n_non = 1_000, 250
        n = n_take + n_non
        takes = np.r_[np.ones(n_take, dtype=bool), np.zeros(n_non, dtype=bool)]
        none = np.zeros(n, dtype=bool)
        weight = np.r_[np.ones(n_take), np.full(n_non, 19_996.0)]
        rng = np.random.default_rng(20261212)
        df = pd.DataFrame(
            {
                "tax_unit_id": np.arange(1, n + 1, dtype=np.int64),
                "state_fips": ["06"] * n,
                "aca_fpl_band": ["100_150"] * n,
                "is_aca_ptc_eligible": [True] * n,
                "takes_up_aca_if_eligible": takes,
                "takes_up_unsubsidized_aca_marketplace": none,
                "reported_has_subsidized_marketplace_health_coverage_at_interview": (
                    none
                ),
                "reported_has_unsubsidized_marketplace_health_coverage_at_interview": (
                    none
                ),
                "tax_unit_weight": weight,
                "aca_unsubsidized_person_weight": np.zeros(n),
                "stable_tax_unit_draw": rng.random(n),
                "aca_fill_draw": rng.random(n),
                "aca_ptc_slcsp": np.full(n, 6_000.0),
                "assigned_aca_ptc": np.full(n, 4_800.0),
                "aca_magi": np.full(n, 20_000.0),
                "aca_fpg": np.full(n, 15_060.0),
            }
        )
        out = derive_us_aca_price_response_inputs(df)
        p_ref = out["aca_take_up_reference_probability"].to_numpy(dtype=np.float64)
        assert p_ref[:n_take] == pytest.approx(2e-4, rel=1e-6)
        draw = out["aca_take_up_draw"].to_numpy(dtype=np.float64)[:n_take]
        for dq in (0.05, 0.3):
            exits = float((draw >= p_ref[:n_take] * np.exp(-dq)).mean())
            assert exits == pytest.approx(1.0 - np.exp(-dq), abs=2.0 / n_take), dq

    @pytest.mark.parametrize("on_domain", [True, False])
    def test_exit_share_weighs_takers_by_their_lanes_weight(
        self, on_domain: bool
    ) -> None:
        # Anchored takers are half the rows but three quarters of the weight
        # the lane ranks by: tax_unit_weight on the domain, the unsubsidized
        # person weight off it. The other weight column is flat, so splitting
        # by count or by the wrong column gives a = 0.5 and a smaller exit share.
        n_take, n_non = 1_000, 250
        n = n_take + n_non
        takes = np.r_[np.ones(n_take, dtype=bool), np.zeros(n_non, dtype=bool)]
        anchored = np.arange(n) < n_take // 2
        none = np.zeros(n, dtype=bool)
        lane_weight = np.where(anchored, 30.0, 10.0)
        flat_weight = np.full(n, 10.0)
        rng = np.random.default_rng(20261211)
        df = pd.DataFrame(
            {
                "tax_unit_id": np.arange(1, n + 1, dtype=np.int64),
                "state_fips": ["06"] * n,
                "aca_fpl_band": ["100_150" if on_domain else "gt_500"] * n,
                "is_aca_ptc_eligible": [on_domain] * n,
                "takes_up_aca_if_eligible": takes if on_domain else none,
                "takes_up_unsubsidized_aca_marketplace": none if on_domain else takes,
                "reported_has_subsidized_marketplace_health_coverage_at_interview": (
                    anchored if on_domain else none
                ),
                "reported_has_unsubsidized_marketplace_health_coverage_at_interview": (
                    none if on_domain else anchored
                ),
                "tax_unit_weight": lane_weight if on_domain else flat_weight,
                "aca_unsubsidized_person_weight": (
                    flat_weight if on_domain else lane_weight
                ),
                "stable_tax_unit_draw": rng.random(n),
                "aca_fill_draw": rng.random(n),
                "aca_ptc_slcsp": np.full(n, 6_000.0),
                "assigned_aca_ptc": np.full(n, 4_800.0 if on_domain else 0.0),
                "aca_magi": np.full(n, 20_000.0),
                "aca_fpg": np.full(n, 15_060.0),
            }
        )
        out = derive_us_aca_price_response_inputs(df)
        draw = out["aca_take_up_draw"].to_numpy(dtype=np.float64)[:n_take]
        p_ref = out["aca_take_up_reference_probability"].to_numpy(dtype=np.float64)
        weight = lane_weight[:n_take]
        for dq in (0.05, 0.3, 1.0):
            exits = draw >= p_ref[:n_take] * np.exp(-dq)
            share = float(weight[exits].sum() / weight.sum())
            # One taker's weight is at most 30 / 20,000 of the total.
            assert share == pytest.approx(1.0 - np.exp(-dq), abs=0.003), dq

    def test_entry_share_holds_near_a_reference_probability_of_one(self) -> None:
        # Takers hold all but 2,000 of 250,002,000 weight, so the non-takers'
        # p_ref clamps to 1 - 1e-4. effective_takes_up_aca adds a non-taker
        # with a positive credit when draw < p_ref - (1 - p_ref) * expm1(dq),
        # so a share -expm1(dq) of them should enter. The absolute 1e-5 guard
        # above p_ref kept every draw above that threshold at dq = -0.05;
        # the guard is now 1e-5 of 1 - p_ref, at least one float32 step
        # (microcosm#1985).
        n_take, n_non = 250, 2_000
        n = n_take + n_non
        takes = np.r_[np.ones(n_take, dtype=bool), np.zeros(n_non, dtype=bool)]
        none = np.zeros(n, dtype=bool)
        rng = np.random.default_rng(20261213)
        stable = rng.random(n)
        # Evenly spaced base draws place the non-takers evenly on their interval.
        stable[n_take:] = (np.arange(n_non) + 0.5) / n_non
        df = pd.DataFrame(
            {
                "tax_unit_id": np.arange(1, n + 1, dtype=np.int64),
                "state_fips": ["06"] * n,
                "aca_fpl_band": ["100_150"] * n,
                "is_aca_ptc_eligible": [True] * n,
                "takes_up_aca_if_eligible": takes,
                "takes_up_unsubsidized_aca_marketplace": none,
                "reported_has_subsidized_marketplace_health_coverage_at_interview": (
                    none
                ),
                "reported_has_unsubsidized_marketplace_health_coverage_at_interview": (
                    none
                ),
                "tax_unit_weight": np.r_[np.full(n_take, 1e6), np.ones(n_non)],
                "aca_unsubsidized_person_weight": np.zeros(n),
                "stable_tax_unit_draw": stable,
                "aca_fill_draw": rng.random(n),
                "aca_ptc_slcsp": np.full(n, 6_000.0),
                "assigned_aca_ptc": np.full(n, 4_800.0),
                "aca_magi": np.full(n, 20_000.0),
                "aca_fpg": np.full(n, 15_060.0),
            }
        )
        out = derive_us_aca_price_response_inputs(df)
        p_ref = out["aca_take_up_reference_probability"].to_numpy(dtype=np.float64)
        draw = out["aca_take_up_draw"].to_numpy(dtype=np.float64)
        p_non = p_ref[n_take:]
        assert p_non == pytest.approx(1.0 - 1e-4, rel=1e-7)
        for dq in (-0.05, -0.3):
            threshold = p_non - (1.0 - p_non) * np.expm1(dq)
            enters = float((draw[n_take:] < threshold).mean())
            # One float32 step is about 6e-4 of the non-takers' interval.
            assert enters == pytest.approx(-np.expm1(dq), abs=2e-3), dq

    def test_zero_weight_unanchored_takers_still_draw_below_p_ref(self) -> None:
        # The anchored takers hold all the taker weight, so a = 1; the split
        # stays below p_ref so the zero-weight unanchored takers still take up.
        n = 12
        takes = np.arange(n) < 9
        df = pd.DataFrame(
            {
                "tax_unit_id": np.arange(1, n + 1, dtype=np.int64),
                "state_fips": ["06"] * n,
                "aca_fpl_band": ["100_150"] * n,
                "is_aca_ptc_eligible": [True] * n,
                "takes_up_aca_if_eligible": takes,
                "takes_up_unsubsidized_aca_marketplace": [False] * n,
                "reported_has_subsidized_marketplace_health_coverage_at_interview": (
                    np.arange(n) < 6
                ),
                "reported_has_unsubsidized_marketplace_health_coverage_at_interview": (
                    [False] * n
                ),
                "tax_unit_weight": [10.0] * 6 + [0.0] * 3 + [10.0] * 3,
                "aca_unsubsidized_person_weight": [0.0] * n,
                "stable_tax_unit_draw": np.linspace(0.05, 0.95, n),
                "aca_fill_draw": np.linspace(0.05, 0.95, n),
                "aca_ptc_slcsp": [6_000.0] * n,
                "assigned_aca_ptc": [4_800.0] * n,
                "aca_magi": [20_000.0] * n,
                "aca_fpg": [15_060.0] * n,
            }
        )
        out = derive_us_aca_price_response_inputs(df)
        draw = out["aca_take_up_draw"].to_numpy(dtype=np.float32)
        p_ref = out["aca_take_up_reference_probability"].to_numpy(dtype=np.float32)
        assert np.array_equal(draw < p_ref, takes)
        assert draw[:6].max() < draw[6:9].min()
        # a = 1 puts the split one float32 step below p_ref, where the
        # zero-weight unanchored takers sit.
        assert np.array_equal(draw[6:9], np.nextafter(p_ref[6:9], np.float32(0.0)))

    def test_refuses_on_domain_unsubsidized_overlap(self) -> None:
        df = pd.DataFrame(
            {
                "state_fips": ["06"],
                "aca_fpl_band": ["100_150"],
                "is_aca_ptc_eligible": [True],
                "takes_up_aca_if_eligible": [True],
                "takes_up_unsubsidized_aca_marketplace": [True],
                "tax_unit_weight": [1.0],
                "stable_tax_unit_draw": [0.5],
                "aca_fill_draw": [0.5],
                "aca_ptc_slcsp": [6_000.0],
                "assigned_aca_ptc": [4_000.0],
                "aca_magi": [20_000.0],
                "aca_fpg": [15_060.0],
            }
        )
        with pytest.raises(ValueError, match="must be False on positive-PTC"):
            derive_us_aca_price_response_inputs(df)

    def test_refuses_off_domain_subsidized_take_up_true(self) -> None:
        df = pd.DataFrame(
            {
                "state_fips": ["06"],
                "aca_fpl_band": ["gt_500"],
                "is_aca_ptc_eligible": [False],
                "takes_up_aca_if_eligible": [True],
                "takes_up_unsubsidized_aca_marketplace": [False],
                "tax_unit_weight": [0.0],
                "stable_tax_unit_draw": [0.5],
                "aca_fill_draw": [0.5],
                "aca_ptc_slcsp": [6_000.0],
                "assigned_aca_ptc": [0.0],
                "aca_magi": [100_000.0],
                "aca_fpg": [15_060.0],
            }
        )
        with pytest.raises(ValueError, match="must be False on off-domain"):
            derive_us_aca_price_response_inputs(df)

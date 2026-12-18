"""The acceptance gates: each failure mode named, each pass earned.

The aggregate-vs-admin tests replay the two real incidents (net-STCG sign
flip, investment-interest blow-up) as the cases the gate must catch.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from microcosm.build import (
    FitWeightRecord,
    GateReport,
    GateResult,
    TargetCoverageRequirement,
    TargetFitRequirement,
    aggregate_admin_gate,
    area_support_gate,
    column_implication_gate,
    default_valued_columns_gate,
    enum_domain_gate,
    export_surface_gate,
    formula_owned_export_gate,
    input_mass_parity_gate,
    ledger_compile_parity_gate,
    ledger_compile_parity_signed_differences,
    macro_realism_gate,
    nonconstant_columns_gate,
    nonnegative_columns_gate,
    parity_gate,
    per_family_fit_gate,
    relative_error_loss,
    source_coverage_gate,
    source_stage_input_coverage_gate,
    support_gate,
    tail_concentration_gate,
    target_fit_gate,
    target_profile_coverage_gate,
    target_surface_gate,
    weights_audit_gate,
)
from microcosm.calibrate import TargetRegistry, TargetSpec


def _area_support(rows=2, ess=2.0, sources=2):
    return pd.DataFrame(
        {
            "geography_level": ["constituency"],
            "area_code": ["C1"],
            "nonzero_households": [rows],
            "effective_sample_size": [ess],
            "nonzero_source_households": [sources],
        }
    )


def test_area_support_reviewed_exclusion_records_measured_shortfalls() -> None:
    record = {"approved_by": "reviewer", "adjudication": "uk-data#123"}
    result = area_support_gate(
        _area_support(),
        area_roster={"constituency": ["C1"]},
        geography_levels=["constituency"],
        minimum_rows=50,
        minimum_effective_sample_size=50.0,
        minimum_distinct_sources=50,
        reviewed_exclusions={"constituency/C1": record},
    )
    assert result.passed
    assert result.details["excluded_area_count"] == 1
    excluded = result.details["reviewed_exclusions"]["constituency/C1"]
    # The area's measured support beside the floors it misses (María's ruling
    # of 2026-10-26 dropped the withholding of microcosm#1301).
    assert excluded == {
        "shortfalls": ["rows 2 < 50", "ESS 2 < 50", "distinct sources 2 < 50"],
        "rows": 2,
        "ess": 2.0,
        "sources": 2,
        "record": record,
    }


def test_area_support_details_and_failures_state_the_area_figures() -> None:
    support = pd.concat(
        [
            _area_support(rows=30, ess=25.5, sources=20),
            _area_support(rows=40, ess=35.0, sources=45).assign(area_code="C2"),
        ],
        ignore_index=True,
    )
    result = area_support_gate(
        support,
        area_roster={"constituency": ["C1", "C2"]},
        geography_levels=["constituency"],
        minimum_rows=50,
        minimum_effective_sample_size=50.0,
        minimum_distinct_sources=50,
        reviewed_exclusions={"constituency/C1": {"reason": "reviewed"}},
    )

    assert result.failures == (
        "constituency/C2: rows 40 < 50, ESS 35 < 50, distinct sources 45 < 50",
    )
    assert result.details["by_geography_level"] == {
        "constituency": {
            "areas_checked": 2,
            "areas_below_floor": 2,
            "minimum_rows": 30,
            "minimum_effective_sample_size": 25.5,
            "minimum_distinct_sources": 20,
        }
    }


def test_area_support_stale_and_unknown_exclusions_fail() -> None:
    stale = area_support_gate(
        _area_support(rows=50, ess=50.0, sources=50),
        area_roster={"constituency": ["C1"]},
        geography_levels=["constituency"],
        minimum_rows=50,
        minimum_effective_sample_size=50.0,
        minimum_distinct_sources=50,
        reviewed_exclusions={"constituency/C1": {"reason": "old"}},
    )
    assert not stale.passed
    assert stale.details["stale_exclusions"] == ["constituency/C1"]

    unknown = area_support_gate(
        _area_support(rows=50, ess=50.0, sources=50),
        area_roster={"constituency": ["C1"]},
        geography_levels=["constituency"],
        minimum_rows=50,
        minimum_effective_sample_size=50.0,
        minimum_distinct_sources=50,
        reviewed_exclusions={"constituency/X": {"reason": "wrong roster"}},
    )
    assert not unknown.passed
    assert unknown.details["unknown_exclusions"] == ["constituency/X"]


def test_area_support_below_floor_follows_the_gate_rule() -> None:
    from microcosm.build.gates import area_support_below_floor

    support = pd.concat(
        [
            _area_support(rows=50, ess=50.0, sources=50),
            _area_support(rows=49, ess=60.0, sources=60).assign(area_code="C2"),
            _area_support(rows=60, ess=49.9, sources=60).assign(area_code="C3"),
            _area_support(rows=60, ess=60.0, sources=49).assign(area_code="C4"),
        ],
        ignore_index=True,
    )
    floors = {
        "minimum_rows": 50,
        "minimum_effective_sample_size": 50.0,
        "minimum_distinct_sources": 50,
    }
    flags = area_support_below_floor(support, **floors)
    assert flags.tolist() == [False, True, True, True]
    gate = area_support_gate(
        support,
        area_roster={"constituency": ["C1", "C2", "C3", "C4"]},
        geography_levels=["constituency"],
        **floors,
    )
    failed = {failure.split(":")[0] for failure in gate.failures}
    assert failed == {
        f"constituency/{code}"
        for code, flag in zip(support["area_code"], flags, strict=True)
        if flag
    }
    # A reviewed exclusion passes the gate but leaves the area flagged.
    excused = area_support_gate(
        support,
        area_roster={"constituency": ["C1", "C2", "C3", "C4"]},
        geography_levels=["constituency"],
        reviewed_exclusions={
            f"constituency/{code}": {"reason": "reviewed"}
            for code in ("C2", "C3", "C4")
        },
        **floors,
    )
    assert excused.passed
    assert area_support_below_floor(support, **floors).tolist() == flags.tolist()


class TestGateResultInvariants:
    def test_pass_with_failures_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot pass with failures"):
            GateResult(name="x", passed=True, failures=("oops",))

    def test_fail_without_reason_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot fail without naming"):
            GateResult(name="x", passed=False)

    def test_report_aggregates(self) -> None:
        report = GateReport(
            (
                GateResult(name="a", passed=True),
                GateResult(name="b", passed=False, failures=("broke",)),
            )
        )
        assert not report.passed
        assert report.failures == ("[b] broke",)
        manifest = report.to_manifest()
        assert manifest["passed"] is False
        assert manifest["gates"]["b"]["failures"] == ["broke"]

    def test_report_manifest_deep_copies_nested_details(self) -> None:
        details = {
            "authority": {"surface": {"sha256": "a" * 64}},
            "targets": [{"name": "person/income", "receipts": ["canonical"]}],
        }
        result = GateResult(name="authority", passed=True, details=details)

        manifest = GateReport((result,)).to_manifest()
        manifest_details = manifest["gates"]["authority"]["details"]

        details["authority"]["surface"]["sha256"] = "b" * 64
        details["targets"][0]["receipts"].append("source-tampered")
        assert manifest_details["authority"]["surface"]["sha256"] == "a" * 64
        assert manifest_details["targets"][0]["receipts"] == ["canonical"]

        manifest_details["authority"]["surface"]["sha256"] = "c" * 64
        manifest_details["targets"][0]["receipts"].append("manifest-tampered")
        assert result.details["authority"]["surface"]["sha256"] == "b" * 64
        assert result.details["targets"][0]["receipts"] == [
            "canonical",
            "source-tampered",
        ]


class TestLedgerCompileParityGate:
    def _registry(self, value: float = 10.0) -> TargetRegistry:
        return TargetRegistry(
            (
                TargetSpec(
                    name="hmrc.tax",
                    entity="person",
                    measure="hmrc/tax",
                    value=value,
                    period=2025,
                    source="fixture",
                    family="hmrc",
                ),
            ),
            country="uk",
        )

    def test_matching_registries_pass(self) -> None:
        result = ledger_compile_parity_gate(self._registry(), self._registry())

        assert result.passed
        assert result.details["expected_count"] == 1
        assert result.details["actual_count"] == 1

    def test_unsigned_gap_fails(self) -> None:
        result = ledger_compile_parity_gate(
            TargetRegistry((), country="uk"),
            self._registry(),
        )

        assert not result.passed
        assert any("target count differs" in failure for failure in result.failures)

    def test_signed_difference_exact_reproduction_passes(self) -> None:
        result = ledger_compile_parity_gate(
            self._registry(11.0),
            self._registry(10.0),
            signed_differences=(
                {
                    "fixture_value": 10.0,
                    "kind": "calibration_drift",
                    "ledger_value": 11.0,
                    "name": "hmrc.tax",
                    "period": 2025,
                    "reason": "reviewed fixture-vintage drift",
                },
            ),
        )

        assert result.passed
        assert result.details["signed_difference_count"] == 1
        assert result.details["signed_differences"] == [
            {
                "live_fixture_value": 10.0,
                "live_kind": "calibration_drift",
                "live_ledger_value": 11.0,
                "name": "hmrc.tax",
                "period": 2025,
                "reason": "reviewed fixture-vintage drift",
                "signed_fixture_value": 10.0,
                "signed_kind": "calibration_drift",
                "signed_ledger_value": 11.0,
            }
        ]

    def test_signed_difference_generator_matches_list_behavior(self) -> None:
        signed_rows = [
            {
                "fixture_value": 10.0,
                "kind": "calibration_drift",
                "ledger_value": 11.0,
                "name": "hmrc.tax",
                "period": 2025,
                "reason": "reviewed fixture-vintage drift",
            }
        ]

        list_result = ledger_compile_parity_gate(
            self._registry(11.0),
            self._registry(10.0),
            signed_differences=signed_rows,
        )
        generator_result = ledger_compile_parity_gate(
            self._registry(11.0),
            self._registry(10.0),
            signed_differences=(row for row in signed_rows),
        )

        assert generator_result.passed == list_result.passed
        assert generator_result.failures == list_result.failures
        assert (
            generator_result.details["signed_difference_count"]
            == (list_result.details["signed_difference_count"])
        )
        assert (
            generator_result.details["signed_differences"]
            == (list_result.details["signed_differences"])
        )

    _UNRESOLVED = (
        {"name": "hmrc.tax", "period": 2025, "reason": "no_fact_at_or_before_period"},
    )
    _SIGNED_ABSENT = (
        {
            "fixture_value": 10.0,
            "kind": "ledger_absent",
            "name": "hmrc.tax",
            "period": 2025,
            "reason": "reviewed: the pinned feed no longer carries this fact",
        },
    )

    def test_signed_ledger_absent_row_passes_with_the_compiles_report(self) -> None:
        # The signed resource classifies a fixture row whose reference did not
        # resolve as ledger_absent. The gate reproduces that kind only from the
        # compile's own report of unsupported references.
        result = ledger_compile_parity_gate(
            TargetRegistry((), country="uk"),
            self._registry(10.0),
            signed_differences=self._SIGNED_ABSENT,
            unsupported=self._UNRESOLVED,
        )

        assert result.passed, result.failures
        assert result.details["unsupported_reference_count"] == 1
        assert result.details["signed_differences"][0]["live_kind"] == "ledger_absent"

    def test_signed_ledger_absent_row_fails_without_the_compiles_report(self) -> None:
        result = ledger_compile_parity_gate(
            TargetRegistry((), country="uk"),
            self._registry(10.0),
            signed_differences=self._SIGNED_ABSENT,
        )

        assert not result.passed
        assert result.failures == (
            "signed ledger parity difference hmrc.tax[2025] changed kind: "
            "signed='ledger_absent', live='fixture_only'.",
        )

    def test_signed_fixture_only_row_fails_once_its_reference_stops_resolving(
        self,
    ) -> None:
        # The other direction: a row signed as a plain fixture-only gap whose
        # reference the compile now reports as unresolved has changed kind.
        result = ledger_compile_parity_gate(
            TargetRegistry((), country="uk"),
            self._registry(10.0),
            signed_differences=({**self._SIGNED_ABSENT[0], "kind": "fixture_only"},),
            unsupported=iter(self._UNRESOLVED),
        )

        assert not result.passed
        assert result.failures == (
            "signed ledger parity difference hmrc.tax[2025] changed kind: "
            "signed='fixture_only', live='ledger_absent'.",
        )

    def test_signed_difference_new_value_at_signed_key_fails(self) -> None:
        result = ledger_compile_parity_gate(
            self._registry(99.0),
            self._registry(10.0),
            signed_differences=(
                {
                    "fixture_value": 10.0,
                    "kind": "calibration_drift",
                    "ledger_value": 11.0,
                    "name": "hmrc.tax",
                    "period": 2025,
                    "reason": "reviewed fixture-vintage drift",
                },
            ),
        )

        assert not result.passed
        assert result.failures == (
            "signed ledger parity difference hmrc.tax[2025] changed "
            "ledger_value: signed=11.0, live=99.0.",
        )

    def test_signed_difference_fixture_value_at_signed_key_fails(self) -> None:
        result = ledger_compile_parity_gate(
            self._registry(11.0),
            self._registry(12.0),
            signed_differences=(
                {
                    "fixture_value": 10.0,
                    "kind": "calibration_drift",
                    "ledger_value": 11.0,
                    "name": "hmrc.tax",
                    "period": 2025,
                    "reason": "reviewed fixture-vintage drift",
                },
            ),
        )

        assert not result.passed
        assert result.failures == (
            "signed ledger parity difference hmrc.tax[2025] changed "
            "fixture_value: signed=10.0, live=12.0.",
        )

    def test_signed_difference_stale_signature_fails(self) -> None:
        result = ledger_compile_parity_gate(
            self._registry(10.0),
            self._registry(10.0),
            signed_differences=(
                {
                    "fixture_value": 10.0,
                    "kind": "calibration_drift",
                    "ledger_value": 11.0,
                    "name": "hmrc.tax",
                    "period": 2025,
                    "reason": "reviewed fixture-vintage drift",
                },
            ),
        )

        assert not result.passed
        assert result.failures == (
            "signed ledger parity difference hmrc.tax[2025] is stale: no live "
            "difference remains.",
        )

    def test_signed_difference_classifier_ignores_equal_value_namespace_drift(
        self,
    ) -> None:
        expected = TargetRegistry(
            (
                TargetSpec(
                    name="dwp.benefit_cap.capped_households",
                    entity="household",
                    measure="incumbent_measure",
                    value=110_637.0,
                    period=2025,
                    source="fixture",
                    family="incumbent",
                ),
            ),
            country="uk",
        )
        actual = TargetRegistry(
            (
                TargetSpec(
                    name="dwp.benefit_cap.capped_households",
                    entity="benunit",
                    measure="ledger_measure",
                    value=110_637.0,
                    period=2025,
                    source="ledger",
                    family="dwp",
                ),
            ),
            country="uk",
        )

        report = ledger_compile_parity_signed_differences(actual, expected)

        assert report["difference_count"] == 0
        assert report["counts_by_kind"] == {}

    def test_gate_ignores_equal_value_namespace_drift(self) -> None:
        expected = TargetRegistry(
            (
                TargetSpec(
                    name="dwp.benefit_cap.capped_households",
                    entity="household",
                    measure="incumbent_measure",
                    value=110_637.0,
                    period=2025,
                    source="fixture",
                    family="incumbent",
                ),
            ),
            country="uk",
        )
        actual = TargetRegistry(
            (
                TargetSpec(
                    name="dwp.benefit_cap.capped_households",
                    entity="benunit",
                    measure="ledger_measure",
                    value=110_637.0,
                    period=2025,
                    source="ledger",
                    family="dwp",
                ),
            ),
            country="uk",
        )

        result = ledger_compile_parity_gate(actual, expected)

        assert result.passed

    def test_signed_difference_classifier_reports_only_value_drift(self) -> None:
        report = ledger_compile_parity_signed_differences(
            self._registry(11.0),
            self._registry(10.0),
        )

        assert report["counts_by_kind"] == {"calibration_drift": 1}
        assert report["differences"] == [
            {
                "fixture_value": 10.0,
                "kind": "calibration_drift",
                "ledger_value": 11.0,
                "name": "hmrc.tax",
                "period": 2025,
                "reason": (
                    "Ledger-compiled value differs from the fixture value at "
                    "this comparison period."
                ),
            }
        ]

    def test_signed_difference_classifier_ignores_unfixture_absences(
        self,
    ) -> None:
        report = ledger_compile_parity_signed_differences(
            TargetRegistry((), country="uk"),
            TargetRegistry((), country="uk"),
            unsupported=(
                {
                    "name": "dwp.uc.households",
                    "period": 2025,
                    "reason": "no_fact_at_or_before_period",
                },
            ),
        )

        assert report["difference_count"] == 0
        assert report["counts_by_kind"] == {}

    def test_signed_difference_classifier_reports_fixture_absences(self) -> None:
        report = ledger_compile_parity_signed_differences(
            TargetRegistry((), country="uk"),
            self._registry(10.0),
            unsupported=(
                {
                    "name": "hmrc.tax",
                    "period": 2025,
                    "reason": "no_fact_at_or_before_period",
                },
            ),
        )

        assert report["counts_by_kind"] == {"ledger_absent": 1}
        assert report["differences"] == [
            {
                "fixture_value": 10.0,
                "kind": "ledger_absent",
                "name": "hmrc.tax",
                "period": 2025,
                "reason": (
                    "Packaged Ledger reference did not resolve for this "
                    "comparison period."
                ),
            }
        ]


class TestParityGate:
    def test_gap_fails_with_the_variable_named(self) -> None:
        result = parity_gate(
            {"snap": 0.1, "net_worth": 0.0},
            {"snap": 0.12, "net_worth": 0.9},
        )
        assert not result.passed
        assert "net_worth" in result.failures[0]

    def test_full_parity_passes(self) -> None:
        result = parity_gate(
            {"snap": 0.1, "net_worth": 0.5},
            {"snap": 0.12, "net_worth": 0.9},
        )
        assert result.passed
        assert result.details["gaps"] == 0

    def test_candidate_extras_are_not_failures(self) -> None:
        result = parity_gate({"snap": 0.1, "tips": 0.004}, {"snap": 0.12})
        assert result.passed

    def test_known_gap_is_exempt_and_recorded(self) -> None:
        result = parity_gate(
            {"snap": 0.1}, {"snap": 0.1, "rare_var": 0.01}, known_gaps=["rare_var"]
        )
        assert result.passed
        assert result.details["exempted"] == ["rare_var"]
        assert result.details["stale_exemptions"] == []
        assert result.details["dormant_exemptions"] == []

    def test_stale_exemption_fails_once_the_candidate_produces_the_layer(self) -> None:
        # The takes_up_medicaid_if_eligible rot case: the exemption predates
        # the candidate producing the layer, and must fail the gate the build
        # after production starts.
        result = parity_gate(
            {"snap": 0.1, "takes_up_medicaid_if_eligible": 0.8},
            {"snap": 0.1, "takes_up_medicaid_if_eligible": 0.85},
            known_gaps=["takes_up_medicaid_if_eligible"],
        )
        assert not result.passed
        assert result.details["stale_exemptions"] == ["takes_up_medicaid_if_eligible"]
        assert "takes_up_medicaid_if_eligible" in result.failures[0]
        assert "remove the exemption" in result.failures[0]

    def test_stale_exemption_fails_even_when_the_reference_lacks_the_layer(
        self,
    ) -> None:
        # Candidate-populated is what makes an exemption a lie; a reference
        # that never carried the layer does not rescue it.
        result = parity_gate(
            {"snap": 0.1, "new_var": 0.3},
            {"snap": 0.1},
            known_gaps=["new_var"],
        )
        assert not result.passed
        assert result.details["stale_exemptions"] == ["new_var"]

    def test_dormant_exemption_is_reported_not_failed(self) -> None:
        # An exemption for a layer this reference never populates is dormant
        # (different reference vintages populate different layers).
        result = parity_gate(
            {"snap": 0.1},
            {"snap": 0.1, "dropped_var": 0.0},
            known_gaps=["dropped_var", "absent_var"],
        )
        assert result.passed
        assert result.details["dormant_exemptions"] == ["absent_var", "dropped_var"]

    def test_stale_exemption_does_not_mask_real_gaps(self) -> None:
        # A stale exemption and an unexempted gap both fail, each named.
        result = parity_gate(
            {"produced_var": 0.5},
            {"produced_var": 0.4, "missing_var": 0.9},
            known_gaps=["produced_var"],
        )
        assert not result.passed
        assert result.details["gaps"] == 1
        assert result.details["stale_exemptions"] == ["produced_var"]
        assert any("missing_var" in failure for failure in result.failures)
        assert any("produced_var" in failure for failure in result.failures)


class TestSupportGate:
    def test_within_donor_support_passes(self) -> None:
        result = support_gate(
            {"stcg": np.asarray([-50.0, 0.0, 120.0])},
            {"stcg": (-100.0, 200.0)},
        )
        assert result.passed

    def test_escape_fails_with_ranges_shown(self) -> None:
        result = support_gate(
            {"stcg": np.asarray([-500.0, 0.0])}, {"stcg": (-100.0, 200.0)}
        )
        assert not result.passed
        assert "outside donor support" in result.failures[0]

    def test_missing_range_declaration_fails(self) -> None:
        result = support_gate({"stcg": np.asarray([1.0])}, {})
        assert not result.passed
        assert "no donor range declared" in result.failures[0]


class TestAreaSupportGate:
    @staticmethod
    def _support(**overrides) -> pd.DataFrame:
        rows = {
            "geography_level": ["constituency", "local_authority"],
            "area_code": ["C1", "L1"],
            "nonzero_households": [60, 70],
            "nonzero_source_households": [55, 65],
            "effective_sample_size": [52.0, 63.0],
        }
        rows.update(overrides)
        return pd.DataFrame(rows)

    def test_passes_both_declared_grains(self) -> None:
        result = area_support_gate(
            self._support(),
            area_roster={"constituency": ["C1"], "local_authority": ["L1"]},
            geography_levels=("constituency", "local_authority"),
            minimum_rows=50,
            minimum_effective_sample_size=50.0,
            minimum_distinct_sources=50,
        )

        assert result.passed
        assert result.details["areas_checked"] == 2
        assert result.details["by_geography_level"]["constituency"] == {
            "areas_checked": 1,
            "areas_below_floor": 0,
            "minimum_rows": 60,
            "minimum_effective_sample_size": 52.0,
            "minimum_distinct_sources": 55,
        }

    def test_names_every_floor_breach(self) -> None:
        result = area_support_gate(
            self._support(
                nonzero_households=[49, 70],
                nonzero_source_households=[48, 65],
                effective_sample_size=[47.5, 63.0],
            ),
            area_roster={"constituency": ["C1"], "local_authority": ["L1"]},
            geography_levels=("constituency", "local_authority"),
            minimum_rows=50,
            minimum_effective_sample_size=50.0,
            minimum_distinct_sources=50,
        )

        assert not result.passed
        assert result.failures == (
            "constituency/C1: rows 49 < 50, ESS 47.5 < 50, distinct sources 48 < 50",
        )

    def test_roster_omission_refuses_instead_of_shrinking_the_surface(self) -> None:
        with pytest.raises(ValueError, match="exactly cover"):
            area_support_gate(
                self._support().iloc[:1],
                area_roster={
                    "constituency": ["C1"],
                    "local_authority": ["L1"],
                },
                geography_levels=("constituency", "local_authority"),
                minimum_rows=50,
                minimum_effective_sample_size=50.0,
                minimum_distinct_sources=50,
            )


class TestAggregateAdminGate:
    def _stcg_anchor(self) -> TargetSpec:
        return TargetSpec(
            name="puf/net_short_term_capital_gains",
            entity="household",
            measure="net_short_term_capital_gains",
            value=-76.8e9,
            signed=True,
            source="IRS SOI (PUF P22250, uprated)",
            family="irs_soi",
        )

    def test_sign_flip_is_caught(self) -> None:
        # The v2 incident: calibration drove net STCG to -$3.9T... and a
        # positive build would be just as wrong. Flip vs the signed anchor:
        result = aggregate_admin_gate(
            {"puf/net_short_term_capital_gains": +3.9e12},
            [self._stcg_anchor()],
        )
        assert not result.passed
        assert "sign flip" in result.failures[0]

    def test_order_of_magnitude_blowup_is_caught(self) -> None:
        # The investment-interest incident: $33.5T against tens of billions.
        anchor = TargetSpec(
            name="soi/investment_interest_expense",
            entity="household",
            measure="investment_interest_expense",
            value=24.0e9,
            source="IRS SOI Table 1.4",
            family="irs_soi",
        )
        result = aggregate_admin_gate(
            {"soi/investment_interest_expense": 33.5e12}, [anchor]
        )
        assert not result.passed
        assert "relative miss" in result.failures[0]

    def test_within_tolerance_passes(self) -> None:
        result = aggregate_admin_gate(
            {"puf/net_short_term_capital_gains": -80e9},
            [self._stcg_anchor()],
        )
        assert result.passed

    def test_declared_but_unmeasured_anchor_fails(self) -> None:
        result = aggregate_admin_gate({}, [self._stcg_anchor()])
        assert not result.passed
        assert "did not measure" in result.failures[0]

    def test_spec_tolerance_overrides_default(self) -> None:
        anchor = TargetSpec(
            name="census/population",
            entity="household",
            measure="household_count",
            value=334e6,
            tolerance=1e6,  # absolute
            source="Census",
            family="census",
        )
        tight_miss = aggregate_admin_gate({"census/population": 340e6}, [anchor])
        assert not tight_miss.passed  # 6M off against a 1M tolerance


class TestPerFamilyFitGate:
    def test_broad_family_miss_cannot_hide(self) -> None:
        names = [f"good/t{i}" for i in range(20)] + [f"bad/t{i}" for i in range(6)]
        errors = [0.01] * 20 + [0.5] * 6
        result = per_family_fit_gate(names, errors)
        assert not result.passed
        assert result.failures and "bad" in result.failures[0]
        # the global average would have looked fine:
        global_share = np.mean(
            [abs(e) <= result.details["hard_within"] for e in errors]
        )
        assert global_share > 0.7

    def test_near_misses_are_diagnostic_not_hard_failures(self) -> None:
        names = [f"cbo/t{i}" for i in range(6)]
        errors = [0.1041] * 6
        result = per_family_fit_gate(names, errors)
        assert result.passed
        assert result.details["family_within_shares"]["cbo"] == 0.0
        assert result.details["family_hard_within_shares"]["cbo"] == 1.0

    def test_small_families_report_but_do_not_gate(self) -> None:
        names = (
            ["good/t0"] * 0
            + [f"good/t{i}" for i in range(10)]
            + [
                "tiny/t0",
                "tiny/t1",
            ]
        )
        errors = [0.01] * 10 + [0.9, 0.9]
        result = per_family_fit_gate(names, errors, min_family_size=5)
        assert result.passed
        assert result.details["family_within_shares"]["tiny"] == 0.0
        assert result.details["family_hard_within_shares"]["tiny"] == 0.0

    def test_misalignment_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must align"):
            per_family_fit_gate(["a/b"], [0.1, 0.2])


class TestRelativeErrorLoss:
    def test_matches_the_calibrator_formula(self) -> None:
        est = np.asarray([110.0, 90.0])
        tgt = np.asarray([100.0, 100.0])
        expected = np.abs((est - tgt) / np.maximum(np.abs(tgt), 1.0)).mean()
        assert relative_error_loss(est, tgt) == pytest.approx(expected)

    def test_accepts_target_loss_weights(self) -> None:
        est = np.asarray([110.0, 90.0])
        tgt = np.asarray([100.0, 100.0])
        weights = np.asarray([10.0, 1.0])
        residual = np.abs((est - tgt) / np.maximum(np.abs(tgt), 1.0))
        expected = np.average(residual, weights=weights)

        assert relative_error_loss(
            est,
            tgt,
            target_loss_weights=weights,
        ) == pytest.approx(expected)

    def test_accepts_target_loss_scales_and_caps_each_row(self) -> None:
        est = np.asarray([1_000.0, 50.0])
        tgt = np.asarray([0.0, 100.0])
        scales = np.asarray([100.0, 100.0])
        expected = np.asarray([10.0, 0.5]).mean()

        assert relative_error_loss(
            est,
            tgt,
            target_loss_scales=scales,
            target_loss_cap=10.0,
        ) == pytest.approx(expected)

    def test_shape_mismatch_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must align"):
            relative_error_loss(np.zeros(2), np.zeros(3))

    def test_weight_shape_mismatch_is_refused(self) -> None:
        with pytest.raises(ValueError, match="target_loss_weights"):
            relative_error_loss(
                np.zeros(2),
                np.zeros(2),
                target_loss_weights=np.zeros(3),
            )


class TestZeroValuedAnchor:
    def test_zero_anchor_gates_on_absolute_scale(self) -> None:
        anchor = TargetSpec(
            name="soi/net_operating_loss_carryforward_count",
            entity="household",
            measure="net_operating_loss_carryforward_count",
            value=0.0,
            source="IRS SOI (no filers expected)",
            family="irs_soi",
        )
        assert aggregate_admin_gate({anchor.name: 0.0}, [anchor]).passed
        assert aggregate_admin_gate({anchor.name: 0.3}, [anchor]).passed
        assert not aggregate_admin_gate({anchor.name: 0.8}, [anchor]).passed


class TestExportedNonzeroGate:
    def test_all_zero_column_fails_with_remedy_named(self) -> None:
        from microcosm.build import exported_nonzero_gate

        result = exported_nonzero_gate({"snap": 0.1, "net_worth": 0.0})
        assert not result.passed
        assert "net_worth" in result.failures[0]
        assert "populate it or remove it upstream" in result.failures[0]

    def test_fully_populated_export_passes(self) -> None:
        from microcosm.build import exported_nonzero_gate

        result = exported_nonzero_gate({"snap": 0.1, "tips": 0.004})
        assert result.passed
        assert result.details["columns_checked"] == 2

    def test_exemption_needs_a_reason(self) -> None:
        from microcosm.build import exported_nonzero_gate

        with pytest.raises(ValueError, match="needs a reason"):
            exported_nonzero_gate({"x": 0.0}, exemptions={"x": ""})

    def test_documented_exemption_passes_and_is_recorded(self) -> None:
        from microcosm.build import exported_nonzero_gate

        result = exported_nonzero_gate(
            {"x": 0.0},
            exemptions={"x": "no NOL filers in 2024 vintage (SOI table 1.4)"},
        )
        assert result.passed
        assert "x" in result.details["exempted"]

    def test_unused_exemptions_are_surfaced(self) -> None:
        from microcosm.build import exported_nonzero_gate

        result = exported_nonzero_gate(
            {"y": 0.5}, exemptions={"gone_var": "documented"}
        )
        assert result.passed
        assert result.details["unused_exemptions"] == ["gone_var"]


class TestNonconstantColumnsGate:
    def test_constant_bool_column_fails_with_remedy_named(self) -> None:
        result = nonconstant_columns_gate(
            {"takes_up_aca_if_eligible": np.asarray([True, True, True])},
            ["takes_up_aca_if_eligible"],
        )
        assert not result.passed
        assert "takes_up_aca_if_eligible" in result.failures[0]
        assert "regenerate upstream source inputs" in result.failures[0]
        assert result.details["constant_values"] == {"takes_up_aca_if_eligible": True}

    def test_nonconstant_columns_pass(self) -> None:
        result = nonconstant_columns_gate(
            {
                "takes_up_aca_if_eligible": np.asarray([True, False]),
                "selected_marketplace_plan_benchmark_ratio": np.asarray([1.0, 0.7]),
            },
            [
                "takes_up_aca_if_eligible",
                "selected_marketplace_plan_benchmark_ratio",
            ],
        )
        assert result.passed
        assert result.details["unique_counts"] == {
            "selected_marketplace_plan_benchmark_ratio": 2,
            "takes_up_aca_if_eligible": 2,
        }

    def test_missing_required_column_fails(self) -> None:
        result = nonconstant_columns_gate({}, ["takes_up_aca_if_eligible"])
        assert not result.passed
        assert "required nonconstant column missing" in result.failures[0]

    def test_reviewed_exclusion_needs_mapping_reason(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            nonconstant_columns_gate(
                {},
                ["takes_up_aca_if_eligible"],
                reviewed_exclusions=["takes_up_aca_if_eligible"],  # type: ignore[arg-type]
            )


class TestDefaultValuedColumnsGate:
    @pytest.mark.parametrize(
        "values",
        [
            pd.Series([pd.NA, pd.NA], dtype="boolean"),
            pd.Series([pd.NA, pd.NA], dtype="string"),
            pd.Series([pd.NaT, pd.NaT], dtype="datetime64[ns]"),
        ],
        ids=["nullable_boolean", "nullable_string", "datetime_nat"],
    )
    def test_pandas_nullable_series_with_no_observations_fails(
        self, values: pd.Series
    ) -> None:
        result = default_valued_columns_gate(
            {"required_input": values},
            {"required_input": 0.0},
        )

        assert not result.passed
        assert result.details["default_valued_columns"] == {"required_input": None}
        assert result.details["no_observed_value_columns"] == ["required_input"]

    def test_column_with_no_finite_or_nonnull_values_fails(self) -> None:
        result = default_valued_columns_gate(
            {"stock_assets": np.asarray([np.nan, np.inf, -np.inf])},
            {"stock_assets": 0.0},
        )

        assert not result.passed
        assert result.failures == (
            "stock_assets: no finite/non-null values were observed; the column "
            "is degenerate and masks a missing or failed imputation — impute it, "
            "drop it, or record a reviewed exclusion.",
        )
        assert result.details["default_valued_columns"] == {"stock_assets": None}
        assert result.details["no_observed_value_columns"] == ["stock_assets"]

    def test_column_stuck_at_engine_default_fails(self) -> None:
        # The constant-40 hours incident: populated, plausible-looking, and
        # identical to the engine default for every record.
        result = default_valued_columns_gate(
            {"weekly_hours_worked_before_lsr": np.asarray([40.0, 40.0, 40.0])},
            {"weekly_hours_worked_before_lsr": 40.0},
        )
        assert not result.passed
        assert "weekly_hours_worked_before_lsr" in result.failures[0]
        assert "engine default" in result.failures[0]
        assert result.details["default_valued_columns"] == {
            "weekly_hours_worked_before_lsr": 40.0
        }

    def test_constant_bool_at_default_fails(self) -> None:
        result = default_valued_columns_gate(
            {"takes_up_snap_if_eligible": np.asarray([True, True])},
            {"takes_up_snap_if_eligible": True},
        )
        assert not result.passed

    def test_constant_enum_name_at_default_fails(self) -> None:
        result = default_valued_columns_gate(
            {"ssn_card_type": np.asarray(["CITIZEN", "CITIZEN"])},
            {"ssn_card_type": "CITIZEN"},
        )
        assert not result.passed

    def test_column_with_signal_passes(self) -> None:
        result = default_valued_columns_gate(
            {"weekly_hours_worked_before_lsr": np.asarray([0.0, 25.0, 40.0])},
            {"weekly_hours_worked_before_lsr": 40.0},
        )
        assert result.passed
        assert result.details["columns_checked"] == 1

    def test_constant_but_not_default_passes_and_is_reported(self) -> None:
        result = default_valued_columns_gate(
            {"pension_contribution_rate": np.asarray([0.05, 0.05])},
            {"pension_contribution_rate": 0.0},
        )
        assert result.passed
        assert result.details["constant_nondefault_columns"] == {
            "pension_contribution_rate": 0.05
        }

    def test_bool_column_never_matches_numeric_default(self) -> None:
        # True == 1 in Python; a flag stuck at True must not be excused by a
        # numeric default of 1.0.
        result = default_valued_columns_gate(
            {"some_flag": np.asarray([True, True])},
            {"some_flag": 1.0},
        )
        assert result.passed
        assert result.details["constant_nondefault_columns"] == {"some_flag": True}

    def test_column_without_declared_default_is_skipped(self) -> None:
        result = default_valued_columns_gate(
            {"HRSWK": np.asarray([0, 0, 0])},
            {},
        )
        assert result.passed
        assert result.details["columns_checked"] == 0

    def test_reviewed_exclusion_accepts_known_degenerate_column(self) -> None:
        result = default_valued_columns_gate(
            {"weekly_hours_worked_before_lsr": np.asarray([40.0, 40.0])},
            {"weekly_hours_worked_before_lsr": 40.0},
            reviewed_exclusions={
                "weekly_hours_worked_before_lsr": "tracked in microcosm#242"
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "weekly_hours_worked_before_lsr": "tracked in microcosm#242"
        }

    def test_stale_exclusion_for_column_with_signal_fails(self) -> None:
        result = default_valued_columns_gate(
            {"weekly_hours_worked_before_lsr": np.asarray([0.0, 40.0])},
            {"weekly_hours_worked_before_lsr": 40.0},
            reviewed_exclusions={
                "weekly_hours_worked_before_lsr": "tracked in microcosm#242"
            },
        )
        assert not result.passed
        assert "Stale reviewed exclusions" in result.failures[0]

    def test_dormant_exclusion_for_absent_column_passes(self) -> None:
        # Different release lines persist different column sets; an exclusion
        # for a column not on this surface must not fail the gate.
        result = default_valued_columns_gate(
            {"employment_income": np.asarray([0.0, 52_000.0])},
            {"employment_income": 0.0},
            reviewed_exclusions={
                "weekly_hours_worked_before_lsr": "tracked in microcosm#242"
            },
        )
        assert result.passed
        assert result.details["dormant_exclusions"] == [
            "weekly_hours_worked_before_lsr"
        ]

    def test_reviewed_exclusion_needs_mapping_reason(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            default_valued_columns_gate(
                {},
                {},
                reviewed_exclusions=["weekly_hours_worked_before_lsr"],  # type: ignore[arg-type]
            )


class TestNonnegativeColumnsGate:
    def test_negative_exported_value_fails_with_column_named(self) -> None:
        result = nonnegative_columns_gate(
            {"auto_loan_interest": [0.0, 125.0, -9.0]},
            ["auto_loan_interest"],
        )
        assert not result.passed
        assert "auto_loan_interest" in result.failures[0]
        assert "below zero" in result.failures[0]
        assert result.details["negative_counts"] == {"auto_loan_interest": 1}

    def test_nonnegative_required_column_passes(self) -> None:
        result = nonnegative_columns_gate(
            {"auto_loan_interest": [0.0, 125.0, float("nan")]},
            ["auto_loan_interest"],
        )
        assert result.passed
        assert result.details["minima"] == {"auto_loan_interest": 0.0}

    def test_missing_required_column_fails(self) -> None:
        result = nonnegative_columns_gate({}, ["auto_loan_interest"])
        assert not result.passed
        assert "required non-negative column missing" in result.failures[0]

    def test_reviewed_exclusion_needs_mapping_reason(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            nonnegative_columns_gate(
                {},
                ["auto_loan_interest"],
                reviewed_exclusions=["auto_loan_interest"],  # type: ignore[arg-type]
            )

    def test_sliceable_column_is_scanned_in_chunks(self) -> None:
        class SliceableColumn:
            shape = (5,)

            def __init__(self) -> None:
                self.slices: list[slice] = []

            def __getitem__(self, key: slice) -> np.ndarray:
                self.slices.append(key)
                return np.asarray([0.0, -1.0, 2.0, 3.0, 4.0])[key]

        column = SliceableColumn()
        result = nonnegative_columns_gate(
            {"auto_loan_interest": column},
            ["auto_loan_interest"],
            chunk_size=2,
        )
        assert not result.passed
        assert column.slices == [slice(0, 2), slice(2, 4), slice(4, 5)]
        assert result.details["negative_counts"] == {"auto_loan_interest": 1}


class TestColumnImplicationGate:
    def test_positive_numeric_rows_require_true_boolean(self) -> None:
        result = column_implication_gate(
            [0.0, 10.0, -1.0, 5.0],
            [False, True, False, False],
            numeric_column="benefit_reported",
            boolean_column="would_claim",
        )

        assert not result.passed
        assert result.details["implicated_rows"] == 2
        assert result.details["violation_count"] == 1
        assert "benefit_reported > 0" in result.failures[0]

    def test_zero_and_negative_rows_do_not_imply_boolean(self) -> None:
        result = column_implication_gate(
            [0.0, -1.0, 1.0],
            [False, False, True],
            numeric_column="benefit_reported",
            boolean_column="would_claim",
        )

        assert result.passed

    def test_evidence_must_be_aligned_and_boolean(self) -> None:
        with pytest.raises(ValueError, match="same shape"):
            column_implication_gate(
                [1.0],
                [True, False],
                numeric_column="x",
                boolean_column="y",
            )
        with pytest.raises(ValueError, match="boolean or integer 0/1"):
            column_implication_gate(
                [1.0],
                [2],
                numeric_column="x",
                boolean_column="y",
            )


class TestFormulaOwnedExportGate:
    def test_formula_owned_column_fails_with_remedy_named(self) -> None:
        result = formula_owned_export_gate(
            ["person_id", "employment_income", "ssi"],
            ["ssi", "income_tax"],
            structural_columns=["person_id"],
        )
        assert not result.passed
        assert result.failures == (
            "ssi: formula-owned engine output exported as an input; "
            "remove it upstream before export.",
        )
        assert result.details["offenders"] == ["ssi"]

    def test_structural_overlap_is_exempted(self) -> None:
        result = formula_owned_export_gate(
            ["person_id", "employment_income"],
            ["person_id", "income_tax"],
            structural_columns=["person_id"],
        )
        assert result.passed
        assert result.details["structural_exemptions"] == ["person_id"]


class TestExportSurfaceGate:
    def test_reference_export_surface_match_passes(self) -> None:
        result = export_surface_gate(
            ["age", "employment_income", "household_id"],
            ["age", "employment_income"],
            candidate_name="microcosm-uk",
            reference_name="eFRS",
            allowed_extra_columns=["household_id"],
        )
        assert result.passed
        assert result.details["allowed_extra_columns"] == ["household_id"]

    def test_missing_reference_column_fails(self) -> None:
        result = export_surface_gate(
            ["age"],
            ["age", "employment_income"],
            candidate_name="microcosm-uk",
            reference_name="eFRS",
        )
        assert not result.passed
        assert "employment_income" in result.failures[0]

    def test_unreviewed_extra_column_fails(self) -> None:
        result = export_surface_gate(
            ["age", "employment_income", "raw_frs_serial"],
            ["age", "employment_income"],
            candidate_name="microcosm-uk",
            reference_name="eFRS",
        )
        assert not result.passed
        assert "raw_frs_serial" in result.failures[0]

    def test_reviewed_missing_reference_column_passes_and_is_recorded(self) -> None:
        result = export_surface_gate(
            ["age"],
            ["age", "legacy_efrs_marker"],
            reviewed_exclusions={
                "legacy_efrs_marker": "reference-only audit field, not a PE input"
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "legacy_efrs_marker": "reference-only audit field, not a PE input"
        }

    def test_reviewed_exclusion_needs_a_reason(self) -> None:
        with pytest.raises(ValueError, match="need reasons"):
            export_surface_gate(["age"], ["age", "x"], reviewed_exclusions={"x": ""})

    def test_reviewed_exclusion_list_is_refused(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            export_surface_gate(
                ["age"],
                ["age", "x"],
                reviewed_exclusions=["x"],  # type: ignore[arg-type]
            )


#: Made-up columns for the structural-column rule: measured inputs, and labels
#: a country declares structural, whose totals a renumbering moves.
_MEASURED_COLUMNS = ("earnings", "rent", "gifts")
_LABEL_COLUMNS = ("row_label", "copy_label", "origin_label")
_MASS = st.floats(min_value=-1e15, max_value=1e15)


def _label_examples(test):
    """Replay the cases a declared label must pass on either side."""

    measured = {"earnings": 10.0, "rent": 4.0}
    cases = (
        # A reference written before the labels were declared totals all of
        # them, and the candidate none: compared, each fails as absent.
        {
            "candidate_labels": {},
            "reference_labels": {
                "row_label": 5e14,
                "copy_label": 7e13,
                "origin_label": 3e14,
            },
        },
        # Both sides total labels that a renumbering moved, one of them to
        # zero; the candidate alone totals another; an exclusion names one.
        {
            "candidate_labels": {
                "row_label": 9e14,
                "copy_label": 0.0,
                "origin_label": 1.0,
            },
            "reference_labels": {"row_label": 5e14, "copy_label": 7e13},
            "excluded": {"row_label"},
        },
    )
    for case in cases:
        arguments = {
            "candidate": measured,
            "reference": measured,
            "excluded": set(),
            "relative_tolerance": 0.5,
            "minimum_reference_total": 0.0,
            **case,
        }
        test = example(**arguments)(test)
    return test


class TestInputMassParityGate:
    @_label_examples
    @given(
        candidate=st.dictionaries(st.sampled_from(_MEASURED_COLUMNS), _MASS),
        reference=st.dictionaries(st.sampled_from(_MEASURED_COLUMNS), _MASS),
        candidate_labels=st.dictionaries(st.sampled_from(_LABEL_COLUMNS), _MASS),
        reference_labels=st.dictionaries(st.sampled_from(_LABEL_COLUMNS), _MASS),
        excluded=st.sets(st.sampled_from(_MEASURED_COLUMNS + _LABEL_COLUMNS)),
        relative_tolerance=st.sampled_from([0.0, 0.5, 2.0]),
        minimum_reference_total=st.sampled_from([0.0, 1.0]),
    )
    def test_declared_structural_columns_are_never_compared(
        self,
        candidate,
        reference,
        candidate_labels,
        reference_labels,
        excluded,
        relative_tolerance,
        minimum_reference_total,
    ) -> None:
        """A declared structural column, on either side or both, is no finding.

        The gate with the labels declared is the gate on the measured columns
        alone (microcosm#931): the same verdict, failures and details, and the
        names of the labels either side carried. A gate that declares none
        adds no detail, so a country that declares none sees no change.
        """

        policy = {
            "relative_tolerance": relative_tolerance,
            "minimum_reference_total": minimum_reference_total,
            "reviewed_exclusions": {name: "Seeded reason." for name in excluded},
        }
        declared = input_mass_parity_gate(
            {**candidate, **candidate_labels},
            {**reference, **reference_labels},
            structural_columns=_LABEL_COLUMNS,
            **policy,
        )
        measured = input_mass_parity_gate(candidate, reference, **policy)

        details = dict(declared.details)
        assert details.pop("skipped_structural_columns") == sorted(
            {*candidate_labels, *reference_labels}
        )
        assert (declared.passed, declared.failures, details) == (
            measured.passed,
            measured.failures,
            dict(measured.details),
        )
        assert "skipped_structural_columns" not in measured.details

    def test_mass_within_tolerance_passes(self) -> None:
        result = input_mass_parity_gate(
            {"student_loan_interest": 18e9, "charitable_cash_donations": 300e9},
            {"student_loan_interest": 22e9, "charitable_cash_donations": 340e9},
            candidate_name="sparse",
            reference_name="dense",
        )
        assert result.passed
        assert result.details["columns_checked"] == 2

    def test_zeroed_input_base_fails(self) -> None:
        result = input_mass_parity_gate(
            {"traditional_ira_contributions": 0.0},
            {"traditional_ira_contributions": 17.4e9},
            candidate_name="sparse",
            reference_name="dense",
        )
        assert not result.passed
        assert "traditional_ira_contributions" in result.failures[0]
        assert "-100.0%" in result.failures[0]

    def test_absent_column_fails(self) -> None:
        result = input_mass_parity_gate(
            {},
            {"tax_unit_childcare_expenses": 81.2e9},
            candidate_name="sparse",
            reference_name="dense",
        )
        assert not result.passed
        assert "absent" in result.failures[0]
        assert result.details["worst_drifts"]["tax_unit_childcare_expenses"] == -1.0

    def test_drift_beyond_tolerance_fails_in_both_directions(self) -> None:
        result = input_mass_parity_gate(
            {"a": 40.0, "b": 160.0},
            {"a": 100.0, "b": 100.0},
            relative_tolerance=0.5,
        )
        assert not result.passed
        assert len(result.failures) == 2

    def test_reference_below_floor_is_skipped(self) -> None:
        result = input_mass_parity_gate(
            {"tiny": 0.0, "material": 2e9, "negative_material": -2e9},
            {"tiny": 5e8, "material": 2e9, "negative_material": -2e9},
            relative_tolerance=0.5,
            minimum_reference_total=1e9,
        )
        assert result.passed
        assert result.details["columns_below_reference_floor"] == 1
        assert result.details["columns_checked"] == 2

    def test_signed_reference_mass_uses_absolute_denominator(self) -> None:
        result = input_mass_parity_gate(
            {"rental_income": -30.0},
            {"rental_income": -100.0},
            relative_tolerance=0.5,
        )
        assert not result.passed
        assert "+70.0%" in result.failures[0]

    def test_reviewed_exclusion_passes_and_is_recorded(self) -> None:
        result = input_mass_parity_gate(
            {"care_expenses": 0.0},
            {"care_expenses": 5e9},
            reviewed_exclusions={
                "care_expenses": "pre-existing zero-mass input, tracked in #26"
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "care_expenses": "pre-existing zero-mass input, tracked in #26"
        }

    def test_unused_reviewed_exclusion_is_reported(self) -> None:
        result = input_mass_parity_gate(
            {"a": 1e10},
            {"a": 1e10},
            reviewed_exclusions={"gone_column": "kept for a retired reference"},
        )
        assert result.passed
        assert result.details["unused_reviewed_exclusions"] == ["gone_column"]

    def test_reviewed_exclusion_needs_a_reason(self) -> None:
        with pytest.raises(ValueError, match="need reasons"):
            input_mass_parity_gate({}, {"a": 1.0}, reviewed_exclusions={"a": ""})

    def test_candidate_only_columns_are_recorded_not_failed(self) -> None:
        result = input_mass_parity_gate(
            {"a": 1e10, "new_input": 5e9},
            {"a": 1e10},
        )
        assert result.passed
        assert result.details["candidate_only_columns"] == ["new_input"]

    def test_negative_tolerance_is_refused(self) -> None:
        with pytest.raises(ValueError, match="relative_tolerance"):
            input_mass_parity_gate({}, {}, relative_tolerance=-0.1)

    def test_non_finite_totals_are_refused(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            input_mass_parity_gate({"a": float("nan")}, {"a": 1e10})


class TestTargetSurfaceGate:
    def test_candidate_can_be_strict_superset_of_reference(self) -> None:
        result = target_surface_gate(
            ["ons/population", "hmrc/income_tax", "dwp/universal_credit"],
            ["ons/population", "hmrc/income_tax"],
            candidate_name="microcosm-uk",
            reference_name="eFRS",
        )
        assert result.passed
        assert result.details["extra_candidate_targets"] == ["dwp/universal_credit"]

    def test_missing_reference_target_fails(self) -> None:
        result = target_surface_gate(
            ["ons/population"],
            ["ons/population", "hmrc/income_tax"],
            candidate_name="microcosm-uk",
            reference_name="eFRS",
        )
        assert not result.passed
        assert "hmrc/income_tax" in result.failures[0]

    def test_reviewed_missing_reference_target_passes_and_is_recorded(self) -> None:
        result = target_surface_gate(
            ["ons/population"],
            ["ons/population", "legacy/benefit_count"],
            reviewed_exclusions={
                "legacy/benefit_count": "retired eFRS target replaced by DWP admin target"
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "legacy/benefit_count": "retired eFRS target replaced by DWP admin target"
        }

    def test_reviewed_exclusion_list_is_refused(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            target_surface_gate(
                ["ons/population"],
                ["ons/population", "hmrc/income_tax"],
                reviewed_exclusions=["hmrc/income_tax"],  # type: ignore[arg-type]
            )


class TestTargetProfileCoverageGate:
    def test_required_target_concept_must_be_present(self) -> None:
        result = target_profile_coverage_gate(
            ["nation/irs/adjusted gross income/total"],
            [
                TargetCoverageRequirement(
                    requirement_id="income_tax",
                    label="Federal income tax",
                    accepted_measures=("income_tax",),
                    accepted_names=("nation/irs/income_tax_total",),
                )
            ],
        )
        assert not result.passed
        assert "income_tax" in result.failures[0]

    def test_requirement_can_match_structured_target_metadata(self) -> None:
        result = target_profile_coverage_gate(
            [
                {
                    "name": "nation/treasury/individual_income_tax",
                    "measure": "income_tax",
                    "family": "treasury",
                }
            ],
            [
                TargetCoverageRequirement(
                    requirement_id="income_tax",
                    label="Federal income tax",
                    accepted_measures=("income_tax",),
                )
            ],
        )
        assert result.passed
        assert result.details["matches_by_requirement"] == {
            "income_tax": ["nation/treasury/individual_income_tax"]
        }

    def test_requirement_metadata_must_match_when_declared(self) -> None:
        requirement = TargetCoverageRequirement(
            requirement_id="jct_salt",
            label="JCT SALT expenditure",
            accepted_names=("nation/jct/salt_deduction_expenditure",),
            required_metadata=(
                ("kind", "neutralize_variable"),
                ("output_variable", "income_tax"),
            ),
        )
        missing_metadata = target_profile_coverage_gate(
            ["nation/jct/salt_deduction_expenditure"], [requirement]
        )
        assert not missing_metadata.passed

        with_metadata = target_profile_coverage_gate(
            [
                {
                    "name": "nation/jct/salt_deduction_expenditure",
                    "kind": "neutralize_variable",
                    "output_variable": "income_tax",
                }
            ],
            [requirement],
        )
        assert with_metadata.passed

    def test_required_metadata_keys_must_be_present(self) -> None:
        requirement = TargetCoverageRequirement(
            requirement_id="snap_state_benefits",
            label="SNAP state benefit totals",
            accepted_families=("usda_snap",),
            required_metadata_keys=("state_fips",),
        )
        missing_key = target_profile_coverage_gate(
            [
                {
                    "name": "usda_snap.fy2024.national_benefits.total_benefits",
                    "family": "usda_snap",
                    "metadata": {"target_role": "snap_total"},
                }
            ],
            [requirement],
        )
        assert not missing_key.passed

        with_key = target_profile_coverage_gate(
            [
                {
                    "name": "usda_snap.fy2024.state_benefits.wro.ca.total_benefits",
                    "family": "usda_snap",
                    "metadata": {"target_role": "snap_total", "state_fips": "06"},
                }
            ],
            [requirement],
        )
        assert with_key.passed

    def test_required_metadata_keys_reject_empty_key(self) -> None:
        with pytest.raises(ValueError, match="non-empty keys"):
            TargetCoverageRequirement(
                requirement_id="bad",
                label="Bad requirement",
                accepted_families=("usda_snap",),
                required_metadata_keys=("",),
            )

    def test_minimum_match_count_is_enforced(self) -> None:
        requirement = TargetCoverageRequirement(
            requirement_id="state_income_tax",
            label="State income tax",
            accepted_name_substrings=("/state_income_tax",),
            min_matches=2,
        )
        fail = target_profile_coverage_gate(
            ["state/CA/state_income_tax"], [requirement]
        )
        assert not fail.passed
        ok = target_profile_coverage_gate(
            ["state/CA/state_income_tax", "state/NY/state_income_tax"],
            [requirement],
        )
        assert ok.passed

    def test_reviewed_exclusion_needs_mapping_reason(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            target_profile_coverage_gate(
                [],
                [
                    TargetCoverageRequirement(
                        requirement_id="income_tax",
                        label="Federal income tax",
                        accepted_measures=("income_tax",),
                    )
                ],
                reviewed_exclusions=["income_tax"],  # type: ignore[arg-type]
            )


class TestMacroRealismGate:
    def test_metrics_inside_bands_pass(self) -> None:
        result = macro_realism_gate(
            {"income_tax_to_gdp": 0.09},
            {"income_tax_to_gdp": (0.07, 0.11)},
        )
        assert result.passed

    def test_missing_and_out_of_band_metrics_fail(self) -> None:
        result = macro_realism_gate(
            {"income_tax_to_gdp": 0.04},
            {
                "income_tax_to_gdp": (0.07, 0.11),
                "agi_to_gdp": (0.50, 0.70),
            },
        )
        assert not result.passed
        assert any("income_tax_to_gdp" in failure for failure in result.failures)
        assert any("agi_to_gdp" in failure for failure in result.failures)

    def test_bad_band_is_refused(self) -> None:
        with pytest.raises(ValueError, match="low > high"):
            macro_realism_gate({"x": 1.0}, {"x": (2.0, 1.0)})


class TestEnumDomainGate:
    def test_valid_enum_names_pass(self) -> None:
        result = enum_domain_gate(
            {"race": ["WHITE", "BLACK", "HISPANIC", "OTHER"]},
            {"race": ("WHITE", "BLACK", "HISPANIC", "OTHER")},
        )
        assert result.passed
        assert result.details["columns_checked"] == 1

    def test_raw_source_codes_fail_with_examples(self) -> None:
        result = enum_domain_gate(
            {"race": [0, 1, 10, 11]},
            {"race": ("WHITE", "BLACK", "HISPANIC", "OTHER")},
        )
        assert not result.passed
        assert result.failures and "race" in result.failures[0]
        assert result.details["invalid_counts"] == {"race": 4}
        assert "10" in result.details["invalid_examples"]["race"]

    def test_enum_class_domains_are_supported(self) -> None:
        import enum

        class Race(enum.Enum):
            WHITE = "white"
            BLACK = "black"

        result = enum_domain_gate({"race": [Race.WHITE, "BLACK"]}, {"race": Race})
        assert result.passed

    def test_partition_domains_restrict_each_row(self) -> None:
        result = enum_domain_gate(
            {"band": ["A", "I", "I", "D"]},
            {"band": tuple("ABCDEFGHI")},
            partitions={"band": ["north", "west", "north", "isle"]},
            partition_domains={
                "band": {
                    "north": tuple("ABCDEFGH"),
                    "west": tuple("ABCDEFGHI"),
                    "isle": ("D",),
                }
            },
        )
        assert not result.passed
        assert result.details["invalid_counts"] == {"band": 1}
        assert result.details["invalid_examples"] == {"band": ["I@north"]}
        assert result.details["partition_allowed_values"]["band"]["isle"] == ["D"]
        assert "outside its partition's domain" in result.failures[0]

    def test_a_label_without_a_domain_fails_its_rows(self) -> None:
        result = enum_domain_gate(
            {"band": ["A", "A"]},
            {"band": ("A", "B")},
            partitions={"band": ["north", "south"]},
            partition_domains={"band": {"north": ("A", "B")}},
        )
        assert not result.passed
        assert result.details["invalid_examples"] == {"band": ["A@south"]}

    def test_a_partition_domain_must_lie_inside_the_enum(self) -> None:
        with pytest.raises(ValueError, match="outside the enum domain"):
            enum_domain_gate(
                {"band": ["A"]},
                {"band": ("A", "B")},
                partitions={"band": ["north"]},
                partition_domains={"band": {"north": ("A", "Z")}},
            )

    def test_partition_labels_must_match_the_values(self) -> None:
        with pytest.raises(ValueError, match="1 partition labels for 2 values"):
            enum_domain_gate(
                {"band": ["A", "B"]},
                {"band": ("A", "B")},
                partitions={"band": ["north"]},
                partition_domains={"band": {"north": ("A", "B")}},
            )
        with pytest.raises(ValueError, match="need the rows' partition labels"):
            enum_domain_gate(
                {"band": ["A"]},
                {"band": ("A", "B")},
                partition_domains={"band": {"north": ("A",)}},
            )

    def test_an_unpartitioned_column_reports_as_before(self) -> None:
        result = enum_domain_gate({"band": ["A", "Z"]}, {"band": ("A", "B")})
        assert sorted(result.details) == [
            "allowed_values",
            "columns_checked",
            "invalid_counts",
            "invalid_examples",
        ]
        assert "outside enum domain" in result.failures[0]


class TestSourceCoverageGate:
    def test_hard_targets_must_be_active_or_reviewed(self) -> None:
        coverage = (
            {
                "family_id": "population_age_sex",
                "role": "hard_target",
                "package_aliases": ("census-pep-state-age-sex",),
            },
        )
        result = source_coverage_gate(coverage)
        assert not result.passed
        assert "census-pep-state-age-sex" in result.failures[0]

    def test_reviewed_hard_target_exclusion_passes_and_is_recorded(self) -> None:
        coverage = (
            {
                "family_id": "population_age_sex",
                "role": "hard_target",
                "package_aliases": ("census-pep-state-age-sex",),
            },
        )
        result = source_coverage_gate(
            coverage,
            reviewed_exclusions={
                "census-pep-state-age-sex": "state-age targets not in this smoke build"
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "census-pep-state-age-sex": "state-age targets not in this smoke build"
        }
        assert result.details["coverage_summary"]["hard_target"] == {
            "families": 1,
            "package_aliases": 1,
            "covered_package_aliases": 0,
            "missing_package_aliases": 0,
            "reviewed_excluded_package_aliases": 1,
        }

    def test_reviewed_hard_target_exclusion_requires_reason(self) -> None:
        coverage = (
            {
                "family_id": "population_age_sex",
                "role": "hard_target",
                "package_aliases": ("census-pep-state-age-sex",),
            },
        )
        result = source_coverage_gate(
            coverage,
            reviewed_exclusions={"census-pep-state-age-sex": ""},
        )
        assert not result.passed
        assert "requires a non-empty string reason" in result.failures[0]
        assert "census-pep-state-age-sex" in result.details["missing_hard_targets"]
        assert result.details["reviewed_exclusions"] == {}
        assert result.details["coverage_summary"]["hard_target"] == {
            "families": 1,
            "package_aliases": 1,
            "covered_package_aliases": 0,
            "missing_package_aliases": 1,
            "reviewed_excluded_package_aliases": 0,
        }

    def test_reviewed_hard_target_exclusion_reason_must_be_string(self) -> None:
        coverage = (
            {
                "family_id": "population_age_sex",
                "role": "hard_target",
                "package_aliases": ("census-pep-state-age-sex",),
            },
        )
        result = source_coverage_gate(
            coverage,
            reviewed_exclusions={"census-pep-state-age-sex": None},
        )
        assert not result.passed
        assert "requires a non-empty string reason" in result.failures[0]
        assert result.details["reviewed_exclusions"] == {}

    def test_reviewed_hard_target_exclusion_requires_mapping(self) -> None:
        coverage = (
            {
                "family_id": "population_age_sex",
                "role": "hard_target",
                "package_aliases": ("census-pep-state-age-sex",),
            },
        )
        with pytest.raises(TypeError, match="mapping from alias to reason"):
            source_coverage_gate(
                coverage,
                reviewed_exclusions=("census-pep-state-age-sex",),
            )

    def test_validation_only_family_cannot_be_a_hard_target(self) -> None:
        coverage = (
            {
                "family_id": "census_cps_spm",
                "role": "validation_only",
                "package_aliases": ("census-cps-spm-2024",),
            },
        )
        result = source_coverage_gate(
            coverage,
            active_target_families=("census_cps_spm",),
        )
        assert not result.passed
        assert "validation-only" in result.failures[0]
        assert result.details["validation_only_families"]["census_cps_spm"][
            "activated_as_hard_target"
        ]

    def test_source_gaps_are_reported_without_failing(self) -> None:
        coverage = (
            {
                "family_id": "usda_wic",
                "role": "source_gap",
                "missing_source_packages": ("USDA FNS WIC program data",),
            },
        )
        result = source_coverage_gate(coverage)
        assert result.passed
        assert result.details["source_gaps"] == {
            "usda_wic": ("USDA FNS WIC program data",)
        }
        assert result.details["coverage_summary"]["source_gap"] == {
            "families": 1,
            "missing_source_packages": 1,
        }

    def test_named_source_coverage_gate_surfaces_manifest_summary(self) -> None:
        coverage = (
            {
                "family_id": "population_age_sex",
                "role": "hard_target",
                "package_aliases": ("census-pep-state-age-sex",),
            },
        )
        result = source_coverage_gate(
            coverage,
            active_target_aliases=("census-pep-state-age-sex",),
            name="us_source_coverage",
        )
        manifest = GateReport((result,)).to_manifest()
        gate = manifest["gates"]["us_source_coverage"]
        assert gate["passed"]
        assert gate["details"]["coverage_summary"]["hard_target"] == {
            "families": 1,
            "package_aliases": 1,
            "covered_package_aliases": 1,
            "missing_package_aliases": 0,
            "reviewed_excluded_package_aliases": 0,
        }


class TestFitWeightRecord:
    def test_accepts_the_resolved_weight_kinds(self) -> None:
        # design/importance/calibrated (WeightKind), none (unweighted), and
        # explicit (a DataFrame vector fit) — the vocabulary microcosm.fit's
        # resolved_weight_kind can emit.
        for kind in ("design", "importance", "calibrated", "none", "explicit"):
            record = FitWeightRecord("some_fit", kind)
            assert record.fit_name == "some_fit"
            assert record.weight_kind == kind

    def test_unknown_weight_kind_is_refused(self) -> None:
        # A fit recorded with an uninterpretable weight kind is unauditable —
        # the same class of failure as an imputation with no declared support.
        with pytest.raises(ValueError, match="weight kind"):
            FitWeightRecord("some_fit", "weighted")

    def test_empty_fit_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="fit_name"):
            FitWeightRecord("", "design")


class TestWeightsAuditGate:
    def test_weighted_fits_pass_and_are_recorded(self) -> None:
        result = weights_audit_gate(
            [
                FitWeightRecord("puf_tax_detail_support", "design"),
                FitWeightRecord("cps_reweight", "calibrated"),
            ]
        )
        assert result.passed
        # The manifest surface: every production fit's resolved kind is on the
        # record, which GateReport.to_manifest() then serializes.
        assert result.details["resolved_weight_kinds"] == {
            "cps_reweight": "calibrated",
            "puf_tax_detail_support": "design",
        }
        assert result.details["unweighted_fits"] == []

    def test_explicit_dataframe_weight_kind_is_weighted_and_passes(self) -> None:
        # A DataFrame fit weighted by a caller-supplied vector resolves to
        # "explicit": weighted, so it is not flagged as an unweighted risk.
        result = weights_audit_gate([FitWeightRecord("df_donor", "explicit")])
        assert result.passed
        assert result.details["resolved_weight_kinds"] == {"df_donor": "explicit"}
        assert result.details["unweighted_fits"] == []

    def test_unlisted_unweighted_fit_fails_with_the_fit_named(self) -> None:
        # The guarantee: a fit that resolved to no weights (the $201T-scale
        # landmine of the legacy stack) blocks the release unless explicitly
        # allowed with a reason.
        result = weights_audit_gate(
            [
                FitWeightRecord("puf_tax_detail_support", "design"),
                FitWeightRecord("scf_net_worth_donor", "none"),
            ]
        )
        assert not result.passed
        assert "scf_net_worth_donor" in result.failures[0]
        assert "unweighted" in result.failures[0]
        assert result.details["unweighted_fits"] == ["scf_net_worth_donor"]

    def test_allowlisted_unweighted_fit_passes_and_is_recorded(self) -> None:
        result = weights_audit_gate(
            [FitWeightRecord("weakly_informative_donor", "none")],
            allowed_unweighted={
                "weakly_informative_donor": (
                    "CPS person weights are weakly informative here; weighting "
                    "is free but unweighted is a reviewed choice (issue #300)."
                )
            },
        )
        assert result.passed
        assert result.details["allowed_unweighted"] == {
            "weakly_informative_donor": (
                "CPS person weights are weakly informative here; weighting "
                "is free but unweighted is a reviewed choice (issue #300)."
            )
        }
        # An allowed-unweighted fit is not reported as a live unweighted risk.
        assert result.details["unweighted_fits"] == []

    def test_allowlist_entry_needs_a_reason(self) -> None:
        # An undocumented allow entry is just a silent unweighted fit with
        # extra steps — the same rule every reviewed-exclusion gate enforces.
        with pytest.raises(ValueError, match="need reasons"):
            weights_audit_gate(
                [FitWeightRecord("donor", "none")],
                allowed_unweighted={"donor": ""},
            )

    def test_allowlist_must_be_a_mapping(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            weights_audit_gate(
                [FitWeightRecord("donor", "none")],
                allowed_unweighted=["donor"],  # type: ignore[arg-type]
            )

    def test_unused_allowlist_entry_is_reported(self) -> None:
        # A weighted fit does not consume its allow entry; the stale entry is
        # surfaced so the register cannot rot.
        result = weights_audit_gate(
            [FitWeightRecord("donor", "design")],
            allowed_unweighted={"retired_donor": "kept for a fit no longer run"},
        )
        assert result.passed
        assert result.details["unused_allowed_unweighted"] == ["retired_donor"]

    def test_allow_entry_for_a_now_weighted_fit_is_reported_as_unused(self) -> None:
        # The allow entry names a fit that is present but resolved weighted;
        # the exemption is no longer live and is reported, not silently kept.
        result = weights_audit_gate(
            [FitWeightRecord("donor", "design")],
            allowed_unweighted={"donor": "used to be unweighted, now design"},
        )
        assert result.passed
        assert result.details["unused_allowed_unweighted"] == ["donor"]

    def test_duplicate_fit_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="[Dd]uplicate fit name"):
            weights_audit_gate(
                [
                    FitWeightRecord("donor", "design"),
                    FitWeightRecord("donor", "none"),
                ]
            )

    def test_audit_round_trips_through_the_release_manifest(self) -> None:
        result = weights_audit_gate(
            [
                FitWeightRecord("puf_tax_detail_support", "design"),
                FitWeightRecord("scf_net_worth_donor", "none"),
            ]
        )
        manifest = GateReport((result,)).to_manifest()
        gate = manifest["gates"]["weights_audit"]
        assert gate["passed"] is False
        assert gate["details"]["resolved_weight_kinds"] == {
            "puf_tax_detail_support": "design",
            "scf_net_worth_donor": "none",
        }
        assert gate["details"]["unweighted_fits"] == ["scf_net_worth_donor"]

    def test_empty_fit_list_passes_but_records_nothing(self) -> None:
        result = weights_audit_gate([])
        assert result.passed
        assert result.details["resolved_weight_kinds"] == {}
        assert result.details["fits_checked"] == 0


class TestSourceStageInputCoverageGate:
    """A validation row's provision-critical input leaf must be produced.

    Replays the #252/#253 class: a validation config scores a provision whose
    effect is driven by a pure-input leaf (``qualified_tuition_expenses``,
    ``qualified_passenger_vehicle_loan_interest``). If no source stage produces
    that leaf, the row validates as a structural zero and nobody notices until
    an external benchmark exposes it. This gate makes that fail the build.
    """

    def test_undeclared_required_leaf_fails_with_variable_named(self) -> None:
        # The #253 signature: education-credit validation needs
        # qualified_tuition_expenses, but no stage declares it.
        result = source_stage_input_coverage_gate(
            {"qualified_tuition_expenses": ("soi_education_credits",)},
            declared_outputs=[
                "employment_income_before_lsr",
                "short_term_capital_gains",
            ],
        )
        assert not result.passed
        assert "qualified_tuition_expenses" in result.failures[0]
        assert "soi_education_credits" in result.failures[0]
        assert result.details["missing"] == ["qualified_tuition_expenses"]

    def test_produced_required_leaf_passes(self) -> None:
        result = source_stage_input_coverage_gate(
            {"student_loan_interest": ("soi_student_loan_interest",)},
            declared_outputs=["student_loan_interest", "home_mortgage_interest"],
        )
        assert result.passed
        assert result.details["required_leaves"] == 1
        assert result.details["missing"] == []

    def test_multiple_consumers_of_a_missing_leaf_are_all_named(self) -> None:
        result = source_stage_input_coverage_gate(
            {
                "qualified_passenger_vehicle_loan_interest": (
                    "obbba_auto_loan_interest",
                    "te_auto_loan_interest",
                )
            },
            declared_outputs=["auto_loan_interest"],
        )
        assert not result.passed
        assert "obbba_auto_loan_interest" in result.failures[0]
        assert "te_auto_loan_interest" in result.failures[0]

    def test_reviewed_exclusion_passes_and_is_recorded(self) -> None:
        result = source_stage_input_coverage_gate(
            {
                "qualified_passenger_vehicle_loan_interest": (
                    "obbba_auto_loan_interest",
                )
            },
            declared_outputs=["auto_loan_interest"],
            reviewed_exclusions={
                "qualified_passenger_vehicle_loan_interest": (
                    "OBBBA auto-loan qualifying-interest input not yet imputed "
                    "(PolicyEngine/microcosm#252)."
                )
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "qualified_passenger_vehicle_loan_interest": (
                "OBBBA auto-loan qualifying-interest input not yet imputed "
                "(PolicyEngine/microcosm#252)."
            )
        }
        assert result.details["missing"] == []

    def test_reviewed_exclusion_needs_a_reason(self) -> None:
        with pytest.raises(ValueError, match="need reasons"):
            source_stage_input_coverage_gate(
                {"x": ("row",)},
                declared_outputs=[],
                reviewed_exclusions={"x": ""},
            )

    def test_reviewed_exclusion_list_is_refused(self) -> None:
        with pytest.raises(TypeError, match="mapping from name to reason"):
            source_stage_input_coverage_gate(
                {"x": ("row",)},
                declared_outputs=[],
                reviewed_exclusions=["x"],  # type: ignore[arg-type]
            )

    def test_stale_exclusion_for_produced_leaf_fails(self) -> None:
        # An exclusion for a leaf a stage now produces is stale: the register
        # must not rot, exactly like the other gates' stale-exclusion checks.
        result = source_stage_input_coverage_gate(
            {"student_loan_interest": ("soi_student_loan_interest",)},
            declared_outputs=["student_loan_interest"],
            reviewed_exclusions={
                "student_loan_interest": "was missing, tracked in #999"
            },
        )
        assert not result.passed
        assert "Stale reviewed exclusions" in result.failures[0]
        assert result.details["stale_exclusions"] == ["student_loan_interest"]

    def test_exclusion_for_unrequired_leaf_is_reported_not_failed(self) -> None:
        # A dormant exclusion for a leaf no row requires is surfaced but does
        # not fail the gate (different release lines validate different rows).
        result = source_stage_input_coverage_gate(
            {"student_loan_interest": ("soi_student_loan_interest",)},
            declared_outputs=["student_loan_interest"],
            reviewed_exclusions={"some_other_leaf": "documented but not required"},
        )
        assert result.passed
        assert result.details["dormant_exclusions"] == ["some_other_leaf"]

    def test_details_map_each_missing_leaf_to_its_consumers(self) -> None:
        result = source_stage_input_coverage_gate(
            {
                "qualified_tuition_expenses": ("soi_education_credits",),
                "student_loan_interest": ("soi_student_loan_interest",),
            },
            declared_outputs=["student_loan_interest"],
        )
        assert not result.passed
        assert result.details["missing_consumers"] == {
            "qualified_tuition_expenses": ["soi_education_credits"]
        }


def _fit_row(name: str, target: float, final_estimate: float) -> dict:
    """A diagnostics-shaped target row (the contract/diagnostics mapping form)."""
    relative_error = (
        (final_estimate - target) / target if target != 0.0 else final_estimate - target
    )
    return {
        "name": name,
        "target": target,
        "final_estimate": final_estimate,
        "relative_error": relative_error,
    }


#: The live Build M SOI Pub 1304 Table 1.4 national dollar rows
#: (microcosm#462): the +634.8% capital-gain-distributions defect and the
#: -25.6% net-capital-gains miss shipped while every exact-name critical
#: requirement passed. These rows are the replay fixture the blanket
#: fit requirement must catch.
_TABLE_1_4_REQUIREMENT = TargetFitRequirement(
    requirement_id="soi_table_1_4_national_dollar_rows",
    label="SOI Pub 1304 Table 1.4 national dollar rows",
    accepted_name_prefixes=("irs_soi.",),
    accepted_name_substrings=(".table_1_4.",),
    accepted_name_suffixes=("_amount@2024",),
    max_abs_relative_error=0.25,
)

_BUILD_M_CGD_ROW = _fit_row(
    "irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount@2024",
    10_155_465_319.0,
    74_617_447_202.0,
)
_BUILD_M_NET_CAPITAL_GAINS_ROW = _fit_row(
    "irs_soi.ty2023.table_1_4.all.net_capital_gains_amount@2024",
    1_270_864_366_489.0,
    945_431_772_792.0,
)
_BUILD_M_WAGES_ROW = _fit_row(
    "irs_soi.ty2023.table_1_4.all.wages_salaries_amount@2024",
    10_773_360_188_645.0,
    10_774_383_029_502.0,
)
_BUILD_M_CGD_RETURNS_ROW = _fit_row(
    "irs_soi.ty2023.table_1_4.all.capital_gain_distributions_returns@2024",
    3_209_131.0,
    3_209_038.0,
)
_HT2_AMOUNT_ROW = _fit_row(
    "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024",
    2_105_345_646_000.0,
    2_067_762_165_736.424,
)


class _FitRowObject:
    """Attribute-shaped row, mirroring calibrate TargetDiagnostic objects."""

    def __init__(self, payload: dict) -> None:
        for key, value in payload.items():
            setattr(self, key, value)


class TestTargetFitRequirement:
    def test_requires_a_selector(self) -> None:
        with pytest.raises(ValueError, match="selector"):
            TargetFitRequirement(
                requirement_id="x",
                label="x",
                max_abs_relative_error=0.25,
            )

    def test_requires_positive_finite_tolerance(self) -> None:
        with pytest.raises(ValueError, match="max_abs_relative_error"):
            TargetFitRequirement(
                requirement_id="x",
                label="x",
                accepted_names=("a",),
                max_abs_relative_error=0.0,
            )
        with pytest.raises(ValueError, match="max_abs_relative_error"):
            TargetFitRequirement(
                requirement_id="x",
                label="x",
                accepted_names=("a",),
                max_abs_relative_error=float("nan"),
            )

    def test_requires_id_label_and_min_matches(self) -> None:
        with pytest.raises(ValueError, match="requirement_id"):
            TargetFitRequirement(
                requirement_id="",
                label="x",
                accepted_names=("a",),
                max_abs_relative_error=0.25,
            )
        with pytest.raises(ValueError, match="label"):
            TargetFitRequirement(
                requirement_id="x",
                label="",
                accepted_names=("a",),
                max_abs_relative_error=0.25,
            )
        with pytest.raises(ValueError, match="min_matches"):
            TargetFitRequirement(
                requirement_id="x",
                label="x",
                accepted_names=("a",),
                max_abs_relative_error=0.25,
                min_matches=0,
            )


class TestTargetFitGate:
    def test_within_tolerance_table_1_4_rows_pass(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_WAGES_ROW, _HT2_AMOUNT_ROW, _BUILD_M_CGD_RETURNS_ROW),
            (_TABLE_1_4_REQUIREMENT,),
        )
        assert result.passed
        assert result.details["matches_by_requirement"] == {
            "soi_table_1_4_national_dollar_rows": [
                "irs_soi.ty2023.table_1_4.all.wages_salaries_amount@2024"
            ]
        }

    @pytest.mark.parametrize(
        "moved_error", [-0.70, -0.61, -0.59, -0.449, -0.26, -0.24, 0.0, 0.26, 0.61]
    )
    @pytest.mark.parametrize("other_error", [-0.26, -0.24, 0.0, 0.24, 0.26])
    def test_a_rejected_row_is_judged_by_its_own_bound_only(
        self, moved_error: float, other_error: float
    ) -> None:
        """A row that the blanket rejects and an interim requirement accepts
        has exactly one bound: its verdict depends on the interim's tolerance
        only, and every other row's on the blanket's only."""
        moved = "irs_soi.ty2023.table_1_4.all.partnership_net_loss_amount@2024"
        other = "irs_soi.ty2023.table_1_4.all.s_corporation_net_loss_amount@2024"
        blanket = replace(_TABLE_1_4_REQUIREMENT, rejected_names=(moved,))
        interim = TargetFitRequirement(
            requirement_id="interim",
            label="interim",
            accepted_names=(moved,),
            max_abs_relative_error=0.60,
        )
        result = target_fit_gate(
            (
                _fit_row(moved, 100.0, 100.0 * (1.0 + moved_error)),
                _fit_row(other, 100.0, 100.0 * (1.0 + other_error)),
            ),
            (blanket, interim),
        )
        assert result.details["matches_by_requirement"] == {
            "soi_table_1_4_national_dollar_rows": [other],
            "interim": [moved],
        }
        assert result.passed == (abs(moved_error) < 0.60 and abs(other_error) < 0.25)
        assert all(moved not in line or "(interim)" in line for line in result.failures)

    def test_a_rejection_never_takes_a_row_out_of_the_gate(self) -> None:
        moved = "irs_soi.ty2023.table_1_4.all.partnership_net_loss_amount@2024"
        blanket = replace(_TABLE_1_4_REQUIREMENT, rejected_names=(moved,))

        unheld = target_fit_gate(
            (_fit_row(moved, 100.0, 100.0), _BUILD_M_WAGES_ROW), (blanket,)
        )
        assert not unheld.passed
        assert unheld.failures == (
            f"{moved}: soi_table_1_4_national_dollar_rows rejects the row and "
            "no other fit requirement of the gate holds it.",
        )
        # A surface without the row (a release from before it was a target)
        # has nothing to hold.
        assert target_fit_gate((_BUILD_M_WAGES_ROW,), (blanket,)).passed

    def test_build_m_capital_gain_distributions_breach_fails(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_CGD_ROW, _BUILD_M_WAGES_ROW),
            (_TABLE_1_4_REQUIREMENT,),
        )
        assert not result.passed
        assert len(result.failures) == 1
        failure = result.failures[0]
        assert "capital_gain_distributions_amount@2024" in failure
        assert "SOI Pub 1304 Table 1.4 national dollar rows" in failure
        assert "6.347" in failure
        assert "0.25" in failure

    def test_build_m_net_capital_gains_breach_fails_too(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_CGD_ROW, _BUILD_M_NET_CAPITAL_GAINS_ROW, _BUILD_M_WAGES_ROW),
            (_TABLE_1_4_REQUIREMENT,),
        )
        assert not result.passed
        assert len(result.failures) == 2
        assert any("net_capital_gains_amount@2024" in line for line in result.failures)

    def test_selector_fields_are_conjunctive(self) -> None:
        # The ht2 national amount row shares the prefix and the suffix but not
        # the ``.table_1_4.`` substring; the table_1_4 returns row shares the
        # prefix and substring but not the ``_amount@`` suffix. Neither may
        # match a requirement naming the Table 1.4 dollar-row class.
        breached_returns = _fit_row(
            "irs_soi.ty2023.table_1_4.all.estate_trust_net_loss_returns@2024",
            36_592.0,
            218_052.0,
        )
        breached_ht2 = _fit_row(
            "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024",
            2_105_345_646_000.0,
            1_000_000_000_000.0,
        )
        result = target_fit_gate(
            (breached_returns, breached_ht2, _BUILD_M_WAGES_ROW),
            (_TABLE_1_4_REQUIREMENT,),
        )
        assert result.passed

    def test_object_rows_match_mapping_rows(self) -> None:
        result = target_fit_gate(
            (_FitRowObject(_BUILD_M_CGD_ROW),),
            (_TABLE_1_4_REQUIREMENT,),
        )
        assert not result.passed
        assert "capital_gain_distributions_amount@2024" in result.failures[0]

    def test_empty_surface_fails_min_matches(self) -> None:
        result = target_fit_gate((_HT2_AMOUNT_ROW,), (_TABLE_1_4_REQUIREMENT,))
        assert not result.passed
        assert "soi_table_1_4_national_dollar_rows" in result.failures[0]
        assert "0 match(es)" in result.failures[0]

    def test_min_matches_floor_is_enforced(self) -> None:
        requirement = TargetFitRequirement(
            requirement_id="table_1_4_dollar_rows",
            label="Table 1.4 dollar rows",
            accepted_name_substrings=(".table_1_4.",),
            accepted_name_suffixes=("_amount@2024",),
            max_abs_relative_error=0.25,
            min_matches=2,
        )
        result = target_fit_gate((_BUILD_M_WAGES_ROW,), (requirement,))
        assert not result.passed
        assert "needs 2" in result.failures[0]

    def test_stale_recorded_relative_error_fails(self) -> None:
        row = dict(_BUILD_M_CGD_ROW)
        row["relative_error"] = 0.0
        result = target_fit_gate((row,), (_TABLE_1_4_REQUIREMENT,))
        assert not result.passed
        assert any("stale relative_error" in line for line in result.failures)

    def test_missing_recorded_relative_error_fails_publish_contract(self) -> None:
        row = {
            "name": _BUILD_M_WAGES_ROW["name"],
            "target": _BUILD_M_WAGES_ROW["target"],
            "final_estimate": _BUILD_M_WAGES_ROW["final_estimate"],
        }
        result = target_fit_gate((row,), (_TABLE_1_4_REQUIREMENT,))
        assert not result.passed
        assert result.failures == (
            f"{_BUILD_M_WAGES_ROW['name']}: missing recorded relative_error; "
            "the publish contract requires a numeric value.",
        )

    def test_non_numeric_target_fails(self) -> None:
        row = dict(_BUILD_M_WAGES_ROW)
        row["target"] = None
        result = target_fit_gate((row,), (_TABLE_1_4_REQUIREMENT,))
        assert not result.passed
        assert any("non-numeric" in line for line in result.failures)

    def test_non_finite_final_estimate_fails(self) -> None:
        row = dict(_BUILD_M_WAGES_ROW)
        row["final_estimate"] = float("inf")
        result = target_fit_gate((row,), (_TABLE_1_4_REQUIREMENT,))
        assert not result.passed
        assert any("non-finite" in line for line in result.failures)

    def test_zero_target_uses_absolute_difference(self) -> None:
        requirement = TargetFitRequirement(
            requirement_id="zero_target",
            label="zero-target row",
            accepted_names=("zero.row@2024",),
            max_abs_relative_error=0.25,
        )
        within = _fit_row("zero.row@2024", 0.0, 0.1)
        assert target_fit_gate((within,), (requirement,)).passed
        beyond = _fit_row("zero.row@2024", 0.0, 0.3)
        assert not target_fit_gate((beyond,), (requirement,)).passed

    def test_reviewed_exclusion_passes_and_is_recorded(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_CGD_ROW, _BUILD_M_WAGES_ROW),
            (_TABLE_1_4_REQUIREMENT,),
            reviewed_exclusions={
                _BUILD_M_CGD_ROW["name"]: "microcosm#462: tracked QRF defect."
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            _BUILD_M_CGD_ROW["name"]: "microcosm#462: tracked QRF defect."
        }

    def test_reviewed_exclusion_requires_reason(self) -> None:
        with pytest.raises(ValueError, match="reason"):
            target_fit_gate(
                (_BUILD_M_CGD_ROW,),
                (_TABLE_1_4_REQUIREMENT,),
                reviewed_exclusions={_BUILD_M_CGD_ROW["name"]: ""},
            )

    def test_stale_reviewed_exclusion_fails(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_WAGES_ROW,),
            (_TABLE_1_4_REQUIREMENT,),
            reviewed_exclusions={
                _BUILD_M_WAGES_ROW["name"]: "was out of tolerance once."
            },
        )
        assert not result.passed
        assert any("Stale reviewed exclusion" in line for line in result.failures)

    def test_unmatched_reviewed_exclusion_fails(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_WAGES_ROW,),
            (_TABLE_1_4_REQUIREMENT,),
            reviewed_exclusions={"never.matched@2024": "dangling entry."},
        )
        assert not result.passed
        assert any(
            "not matched by any fit requirement" in line for line in result.failures
        )

    def test_excluded_rows_still_count_toward_min_matches(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_CGD_ROW,),
            (_TABLE_1_4_REQUIREMENT,),
            reviewed_exclusions={
                _BUILD_M_CGD_ROW["name"]: "microcosm#462: tracked QRF defect."
            },
        )
        assert result.passed

    def test_details_carry_relative_errors_and_worst_offenders(self) -> None:
        result = target_fit_gate(
            (_BUILD_M_CGD_ROW, _BUILD_M_NET_CAPITAL_GAINS_ROW, _BUILD_M_WAGES_ROW),
            (_TABLE_1_4_REQUIREMENT,),
        )
        errors = result.details["relative_errors"]
        assert errors[_BUILD_M_CGD_ROW["name"]] == pytest.approx(6.3475, abs=5e-4)
        worst = list(result.details["worst_offenders"])
        assert worst[0] == _BUILD_M_CGD_ROW["name"]


class TestTailConcentrationGate:
    def _build_m_signature(self) -> tuple[np.ndarray, np.ndarray]:
        """The microcosm#462 non_sch_d_capital_gains tail point-mass, to scale.

        2,295 nonzero records; the top 100 weighted records carry ~89% of the
        weighted dollar mass via a repeated $594,484 donor-ceiling value.
        """
        body_values = np.full(2_195, 2_979.0)
        body_weights = np.full(2_195, 1_400.0)
        tail_values = np.full(100, 594_484.0)
        tail_weights = np.full(100, 1_117.0)
        values = np.concatenate([body_values, tail_values])
        weights = np.concatenate([body_weights, tail_weights])
        return values, weights

    def test_build_m_point_mass_signature_fails(self) -> None:
        values, weights = self._build_m_signature()
        result = tail_concentration_gate(
            {"non_sch_d_capital_gains": values},
            {"non_sch_d_capital_gains": weights},
        )
        assert not result.passed
        failure = result.failures[0]
        assert "non_sch_d_capital_gains" in failure
        assert "top 100" in failure
        share = result.details["top_share"]["non_sch_d_capital_gains"]
        assert share == pytest.approx(0.89, abs=0.02)

    def test_dispersed_mass_passes(self) -> None:
        rng = np.random.default_rng(462)
        values = rng.lognormal(mean=8.0, sigma=1.0, size=2_295)
        weights = np.full(2_295, 1_400.0)
        result = tail_concentration_gate(
            {"non_sch_d_capital_gains": values},
            {"non_sch_d_capital_gains": weights},
        )
        assert result.passed
        share = result.details["top_share"]["non_sch_d_capital_gains"]
        assert share < 0.5

    def test_share_at_threshold_passes(self) -> None:
        # 10 records of mass 3 and 90 of mass 1: top-10 share is exactly 0.25.
        values = np.concatenate([np.full(10, 3.0), np.full(90, 1.0)])
        weights = np.ones(100)
        result = tail_concentration_gate(
            {"column": values},
            {"column": weights},
            top_k=10,
            max_top_share=0.25,
            min_nonzero_records=50,
        )
        assert result.passed

    def test_thin_columns_are_skipped_and_reported(self) -> None:
        values = np.concatenate([np.full(10, 594_484.0), np.zeros(90)])
        weights = np.ones(100)
        result = tail_concentration_gate(
            {"thin": values},
            {"thin": weights},
            top_k=5,
            min_nonzero_records=50,
        )
        assert result.passed
        assert result.details["thin_columns"] == {"thin": 10}

    def test_thin_reviewed_exclusion_is_dormant(self) -> None:
        result = tail_concentration_gate(
            {"thin": np.ones(10)},
            {"thin": np.ones(10)},
            reviewed_exclusions={"thin": "Documented while inactive."},
        )

        assert result.passed
        assert result.details["reviewed_exclusions"] == {}
        assert result.details["stale_exclusions"] == []
        assert result.details["dormant_exclusions"] == ["thin"]

    def test_all_zero_column_is_thin_not_failing(self) -> None:
        result = tail_concentration_gate(
            {"empty": np.zeros(1_000)},
            {"empty": np.ones(1_000)},
        )
        assert result.passed
        assert result.details["thin_columns"] == {"empty": 0}

    def test_zero_weight_records_carry_no_mass(self) -> None:
        # Nonzero values on zero-weight records are not weighted carriers: 40
        # weighted carriers is under the floor, so the column is thin.
        values = np.concatenate([np.full(40, 100.0), np.full(160, 100.0)])
        weights = np.concatenate([np.ones(40), np.zeros(160)])
        result = tail_concentration_gate(
            {"column": values},
            {"column": weights},
            top_k=5,
            min_nonzero_records=50,
        )
        assert result.passed
        assert result.details["thin_columns"] == {"column": 40}

    def test_signed_values_use_absolute_mass(self) -> None:
        values, weights = self._build_m_signature()
        result = tail_concentration_gate(
            {"signed": -values},
            {"signed": weights},
        )
        assert not result.passed

    def test_missing_weights_are_refused(self) -> None:
        with pytest.raises(ValueError, match="weights"):
            tail_concentration_gate({"column": np.ones(600)}, {})

    def test_misaligned_weights_are_refused(self) -> None:
        with pytest.raises(ValueError, match="align"):
            tail_concentration_gate(
                {"column": np.ones(600)},
                {"column": np.ones(599)},
            )

    def test_top_k_must_sit_inside_the_support_floor(self) -> None:
        with pytest.raises(ValueError, match="min_nonzero_records"):
            tail_concentration_gate(
                {"column": np.ones(600)},
                {"column": np.ones(600)},
                top_k=100,
                min_nonzero_records=100,
            )

    def test_share_threshold_bounds_are_validated(self) -> None:
        with pytest.raises(ValueError, match="max_top_share"):
            tail_concentration_gate(
                {"column": np.ones(600)},
                {"column": np.ones(600)},
                max_top_share=1.0,
            )
        with pytest.raises(ValueError, match="top_k"):
            tail_concentration_gate(
                {"column": np.ones(600)},
                {"column": np.ones(600)},
                top_k=0,
            )

    def test_reviewed_exclusion_passes_and_is_recorded(self) -> None:
        values, weights = self._build_m_signature()
        result = tail_concentration_gate(
            {"non_sch_d_capital_gains": values},
            {"non_sch_d_capital_gains": weights},
            reviewed_exclusions={
                "non_sch_d_capital_gains": "microcosm#462: Build N QRF fix owns this."
            },
        )
        assert result.passed
        assert result.details["reviewed_exclusions"] == {
            "non_sch_d_capital_gains": "microcosm#462: Build N QRF fix owns this."
        }

    def test_reviewed_exclusion_requires_reason(self) -> None:
        values, weights = self._build_m_signature()
        with pytest.raises(ValueError, match="reason"):
            tail_concentration_gate(
                {"non_sch_d_capital_gains": values},
                {"non_sch_d_capital_gains": weights},
                reviewed_exclusions={"non_sch_d_capital_gains": ""},
            )

    def test_stale_reviewed_exclusion_fails(self) -> None:
        values = np.ones(2_295)
        weights = np.full(2_295, 1_400.0)
        result = tail_concentration_gate(
            {"column": values},
            {"column": weights},
            reviewed_exclusions={"column": "was concentrated once."},
        )
        assert not result.passed
        assert any("Stale reviewed exclusion" in line for line in result.failures)

    def test_exclusion_for_absent_column_is_dormant_not_failing(self) -> None:
        result = tail_concentration_gate(
            {"column": np.ones(600)},
            {"column": np.ones(600)},
            reviewed_exclusions={"other_column": "different release line."},
        )
        assert result.passed
        assert result.details["dormant_exclusions"] == ["other_column"]

    def test_details_are_json_ready(self) -> None:
        import json as json_module

        values, weights = self._build_m_signature()
        result = tail_concentration_gate(
            {"non_sch_d_capital_gains": values},
            {"non_sch_d_capital_gains": weights},
        )
        json_module.dumps(dict(result.details))

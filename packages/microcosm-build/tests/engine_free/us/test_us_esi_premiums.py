"""US ESI premium stage tests (microcosm #454).

Invariants the stage and its gates must hold for every valid input:

* **Conservation**: the weighted employer share over every policyholder (the
  column plus the other policyholders' share at the same scale factor) equals
  the BEA NIPA 7.8 line 17 anchor of the build year, whatever the frame. The
  column total is the anchor times the employed policyholders' share of the
  weighted raw mass, so it equals the anchor exactly when no one outside the
  column carries an employer share.
* **Monotonicity**: pricing a policyholder outside the column never raises a
  worker's premium.
* **Bounds**: the output is finite and nonnegative.
* **Structural zeros**: no employer premium outside employed policyholders
  with an employer, nor where the employer pays none.
* **Proportionality**: every employer premium is the same multiple of its
  MEPS-IC cell share.
* **Cell reconciliation**: a cohort with MEPS-IC's own pays-all / pays-some
  mix reproduces the cell's published employer mean.
* **Determinism and order invariance**: values depend on the person and the
  frame's weighted raw mass, never on the seed or row order; support clones
  agree.
* **Weight homogeneity**: scaling every weight by ``c`` leaves the total at
  the anchor and scales each person's value by ``1 / c``.

A scalar, per-person reference implementation of the declared rules is run
against the vectorized stage on generated frames (differential test).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime import (
    US_ESI_EMPLOYER_PREMIUM_COLUMN,
    US_ESI_PREMIUMS_NONCONSTANT_PERSON_COLUMNS,
    US_ESI_PREMIUMS_OUTPUT_COLUMNS,
    US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS,
    US_ESI_PREMIUMS_STAGE_NAME,
    US_SOURCE_MANIFEST,
    derive_us_employer_esi_premiums_from_manifest,
    load_meps_ic_esi_premium_cells,
    us_esi_premiums_anchor_gate,
    us_esi_premiums_signal_gate,
    us_esi_premiums_stage_spec,
    us_esi_premiums_summary,
    with_us_esi_premium_inputs,
)
from microcosm.build.us_runtime import esi_premiums as esi
from microcosm.build.us_runtime.asec_census_person_columns import (
    ASEC_CENSUS_PERSON_COLUMNS,
)
from microcosm.build.us_runtime.esi_premiums import (
    meps_ic_private_active_employer_totals,
    refuse_unassigned_us_esi_premiums,
    us_esi_anchor_missing_columns,
    us_esi_anchor_scale_factor,
    us_esi_anchor_universe_premiums,
)
from microcosm.build.us_runtime.release_input_coverage import (
    us_release_input_coverage_required_columns,
    us_release_input_coverage_reviewed_exclusions,
    us_release_reform_coverage_probes,
)
from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    with_fragmented_table,
)
from test_support.paths import paths_for

TIME_PERIOD = 2024
#: BEA NIPA Table 7.8 line 17 (B4923C), CY2024, 2026-09-30 vintage: the scale
#: anchor (decision d1317).
ANCHOR = 977_034e6
#: CMS NHE Table 24 employer contribution, CY2024: the recorded cross-check.
NHE = 1_047_000e6
EMPLOYER = US_ESI_EMPLOYER_PREMIUM_COLUMN
_REPOSITORY_ROOT = paths_for("microcosm-build").repository
_CELLS = load_meps_ic_esi_premium_cells()
_STATES = sorted(int(state) for state in _CELLS["state_census_division"])

#: An employed private-sector self-only policyholder in a large California
#: firm whose employer pays some of the premium.
_BASE_ROW = {
    "NOW_OWNGRP": 1,
    "NOW_HIPAID": 2,
    "NOW_GRPFTYP": 2,
    "NOW_GRPFTYP2": 3,
    "PEMLR": 1,
    "NOEMP": 6,
    "PEIO1COW": 4,
    "state_fips": 6,
}
_NO_COVERAGE = {"NOW_OWNGRP": 2, "NOW_HIPAID": 0, "NOW_GRPFTYP": 0, "NOW_GRPFTYP2": 0}


def _frame(
    rows: list[dict],
    *,
    weights: list[float] | np.ndarray | None = None,
    state_on_household: bool = True,
) -> Frame:
    """One household per person; State lives on the household table."""

    records = []
    for index, row in enumerate(rows):
        record = dict(_BASE_ROW)
        record.update(row)
        record.setdefault("person_id", index + 1)
        record.setdefault("source_year", 2024)
        record.setdefault("source_household_id", index + 1)
        record.setdefault("source_person_id", 1)
        records.append(record)
    person = pd.DataFrame(records)
    count = len(person)
    ids = np.arange(1, count + 1, dtype="int64")
    person["person_household_id"] = ids
    person["person_tax_unit_id"] = ids + 1_000_000
    person["person_spm_unit_id"] = ids + 2_000_000
    person["person_family_id"] = ids + 3_000_000
    person["person_marital_unit_id"] = ids + 4_000_000
    household = pd.DataFrame({"household_id": ids})
    if state_on_household:
        household["state_fips"] = person.pop("state_fips").to_numpy()
    values = np.ones(count) if weights is None else np.asarray(weights, dtype=float)
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": pd.DataFrame({"tax_unit_id": ids + 1_000_000}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids + 2_000_000}),
            "family": pd.DataFrame({"family_id": ids + 3_000_000}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids + 4_000_000}),
        },
        US_SCHEMA,
        {"household": Weights(values=values, kind=WeightKind.DESIGN)},
    )


def _run(rows, *, weights=None, seed: int = 0, time_period: int = TIME_PERIOD) -> Frame:
    return with_us_esi_premium_inputs(
        _frame(rows, weights=weights), seed=seed, time_period=time_period
    )


def _values(frame: Frame, column: str) -> np.ndarray:
    return frame.table("person")[column].to_numpy(dtype=float)


def _weights(frame: Frame) -> np.ndarray:
    return np.asarray(frame.resolve_weights("person").values, dtype=float)


def _private(tier: str, measure: str, state: int, size: str) -> float:
    return _CELLS["private_state_2025"][tier][measure]["rows"][f"{state:02d}"][size]


def _no_contribution(tier: str, size: str) -> float:
    return _CELLS["no_contribution_share_2025"][tier][size] / 100.0


def _column_total(frame: Frame) -> float:
    return float(_weights(frame) @ _values(frame, EMPLOYER))


def _reweighted(frame: Frame, weights: np.ndarray) -> Frame:
    """The same people at different household weights (a calibrated export)."""

    return Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        US_SCHEMA,
        {"household": Weights(values=np.asarray(weights), kind=WeightKind.DESIGN)},
    )


def _realistic_rows(count: int = 400) -> list[dict]:
    """A mix whose weighted shares sit inside the signal-gate bands."""

    rows: list[dict] = []
    for index in range(count):
        state = _STATES[index % len(_STATES)]
        kind = index % 20
        if kind < 4:  # 20% employed policyholders, employer pays some
            tier = (index // 20) % 3 + 1
            rows.append(
                {
                    "NOW_GRPFTYP2": tier,
                    "NOW_GRPFTYP": 1 if tier in (1, 2) else 2,
                    "NOEMP": (index // 7) % 7,
                    "PEIO1COW": (1, 2, 3, 4, 5, 6)[(index // 3) % 6],
                    "state_fips": state,
                }
            )
        elif kind == 4:  # employer pays all
            rows.append({"NOW_HIPAID": 1, "state_fips": state})
        elif kind == 5:  # retiree policyholder: priced, outside the column
            rows.append({"PEMLR": 5, "PEIO1COW": 0, "NOEMP": 0, "state_fips": state})
        else:  # no employment-based coverage of their own
            rows.append(
                {
                    **_NO_COVERAGE,
                    "PEMLR": (0, 1, 5, 7)[index % 4],
                    "state_fips": state,
                }
            )
    return rows


# --- the manifest contract ---------------------------------------------------


class TestManifestDeclaration:
    def test_stage_declares_its_output_and_the_reviewed_operations(self) -> None:
        spec = us_esi_premiums_stage_spec()
        assert spec.stage == US_ESI_PREMIUMS_STAGE_NAME == "meps_esi_premiums"
        assert tuple(spec.outputs) == US_ESI_PREMIUMS_OUTPUT_COLUMNS
        assert US_ESI_PREMIUMS_OUTPUT_COLUMNS == (EMPLOYER,)
        assert US_ESI_PREMIUMS_NONCONSTANT_PERSON_COLUMNS == (EMPLOYER,)
        assert [operation.kind for operation in spec.operations] == [
            "read_table",
            "derive_employer_sponsored_insurance_premiums",
        ]
        assert spec is not None and US_SOURCE_MANIFEST.stage_map()[spec.stage]

    def test_handlers_are_registered(self) -> None:
        handlers = us_source_operation_handlers()
        assert (
            handlers["derive_employer_sponsored_insurance_premiums"]
            is derive_us_employer_esi_premiums_from_manifest
        )
        # The pre-tax employee premium is not this stage's: the engine treats
        # it as disjoint from the reported premium (policyengine-us#10046).
        assert "derive_pre_tax_health_insurance_premiums" not in handlers

    def test_manifest_pins_the_cells_the_anchor_and_every_source_pdf(self) -> None:
        spec = us_esi_premiums_stage_spec()
        employer = spec.operations[1].parameters
        assert employer["cells_sha256"] == esi._CELLS_SHA256
        assert employer["anchor"]["table"].startswith("NIPA Table 7.8")
        assert employer["anchor"]["row"] == esi.EMPLOYER_PREMIUM_ANCHOR["row"]
        assert "B4923C" in employer["anchor"]["row"]
        assert employer["anchor"]["values"]["2024"] == ANCHOR
        assert employer["anchor_universe"] == "NOW_OWNGRP == 1"
        assert "PEMLR in (1, 2)" in employer["universe"]
        # A zip member is addressed as "<zip url>!<member>".
        pinned = {
            artifact["locator"].split("!")[0]: artifact["sha256"]
            for artifact in spec.artifacts
            if artifact.get("sha256")
        }
        for source in _CELLS["sources"].values():
            assert pinned[source["url"]] == source["sha256"]
        for pin in (esi.EMPLOYER_PREMIUM_ANCHOR, esi.EMPLOYER_PREMIUM_CROSS_CHECK):
            assert pinned[pin["source"]] == pin["sha256"]

    def test_a_drifted_manifest_operation_is_refused(self, monkeypatch) -> None:
        monkeypatch.setattr(
            esi,
            "_EMPLOYER_PREMIUM_PARAMETERS",
            {**esi._EMPLOYER_PREMIUM_PARAMETERS, "tier_column": "NOW_GRPFTYP"},
        )
        with pytest.raises(ValueError, match="drifted"):
            us_esi_premiums_stage_spec()

    def test_the_restored_census_columns_are_the_ones_the_stage_requires(self) -> None:
        restored = {column.name: column for column in ASEC_CENSUS_PERSON_COLUMNS}
        for name in ("NOW_OWNGRP", "NOW_HIPAID", "NOW_GRPFTYP", "NOW_GRPFTYP2"):
            assert restored[name].domain == esi._CODE_DOMAINS[name]
        assert restored["PEMLR"].domain == esi._CODE_DOMAINS["PEMLR"]
        assert restored["NOEMP"].domain == esi._CODE_DOMAINS["NOEMP"]
        assert set(restored) >= set(US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS) - {
            "PEIO1COW",
            "state_fips",
        }


# --- the packaged MEPS-IC cells -----------------------------------------------


class TestCells:
    def test_digest_is_pinned(self, monkeypatch) -> None:
        monkeypatch.setattr(esi, "_CELLS_SHA256", "0" * 64)
        with pytest.raises(SourceRuntimeError, match="not the reviewed"):
            load_meps_ic_esi_premium_cells()

    def test_national_rows_are_the_published_ahrq_figures(self) -> None:
        rows = _CELLS["private_state_2025"]
        assert rows["single"]["premium"]["rows"]["US"]["total"] == 9_025
        assert rows["family"]["premium"]["rows"]["US"]["total"] == 26_281
        assert rows["employee_plus_one"]["premium"]["rows"]["US"]["total"] == 17_901
        prior = _CELLS["private_national_2024"]
        # MEPS-IC Research Findings #54 (2024).
        assert prior["single"]["premium"]["total"] == 8_486
        assert prior["single"]["employee_contribution"]["total"] == 1_789
        assert prior["family"]["premium"]["total"] == 24_540
        assert prior["family"]["employee_contribution"]["total"] == 7_216
        assert prior["employee_plus_one"]["premium"]["total"] == 16_931
        assert prior["employee_plus_one"]["employee_contribution"]["total"] == 4_707

    def test_every_state_and_division_has_a_cell(self) -> None:
        divisions = _CELLS["state_census_division"]
        assert len(divisions) == 51
        assert len(set(divisions.values())) == 9
        for tier in _CELLS["tiers"]:
            for measure in ("premium", "employee_contribution"):
                rows = _CELLS["private_state_2025"][tier][measure]["rows"]
                assert set(rows) == {"US", *divisions}
                public = _CELLS["public_division_2024"][tier][measure]["rows"]
                assert set(public) == {"US", *set(divisions.values())}

    def test_suppressed_cells_are_the_nine_small_firm_contributions(self) -> None:
        suppressed = {
            (tier, measure, state, size)
            for tier in _CELLS["tiers"]
            for measure in ("premium", "employee_contribution")
            for state, row in _CELLS["private_state_2025"][tier][measure][
                "rows"
            ].items()
            for size in ("total", "lt50", "50plus")
            if row[size] is None
        }
        assert suppressed == {
            ("employee_plus_one", "employee_contribution", state, "lt50")
            for state in ("02", "21", "45", "46")
        } | {
            ("family", "employee_contribution", state, "lt50")
            for state in ("02", "10", "35", "45", "54")
        }

    def test_every_resolved_cell_leaves_a_positive_employer_share(self) -> None:
        for tier in _CELLS["tiers"]:
            for state in _CELLS["state_census_division"]:
                for size in ("total", "lt50", "50plus"):
                    premium = esi._private_cell(_CELLS, tier, "premium", state, size)
                    paid = esi._private_cell(
                        _CELLS, tier, "employee_contribution", state, size
                    )
                    assert 0 < paid < premium < 60_000
                    # The contribution of an employee who pays one still
                    # leaves the employer a share.
                    assert paid / (1 - _no_contribution(tier, size)) < premium
            for division in set(_CELLS["state_census_division"].values()):
                for column in ("state", "all_state_and_local"):
                    premium = esi._government_cell(
                        _CELLS, tier, "premium", division, column
                    )
                    paid = esi._government_cell(
                        _CELLS, tier, "employee_contribution", division, column
                    )
                    assert 0 < paid < premium < 60_000
                    assert paid / (1 - _no_contribution(tier, "50plus")) < premium

    def test_no_contribution_shares_are_the_published_national_rows(self) -> None:
        # MEPS-IC 2025 Tables II.C.4.a, II.D.4.a and II.E.4.a, United States.
        published = {
            "single": {"total": 13.0, "lt50": 35.5, "50plus": 8.7},
            "family": {"total": 7.7, "lt50": 28.6, "50plus": 4.6},
            "employee_plus_one": {"total": 6.0, "lt50": 23.1, "50plus": 3.6},
        }
        for tier, row in published.items():
            table = _CELLS["no_contribution_share_2025"][tier]
            assert {size: table[size] for size in row} == row
            assert "required no" in table["title"]

    def test_private_enrollment_rows_price_the_active_employee_total(self) -> None:
        totals = meps_ic_private_active_employer_totals(_CELLS)
        rows = _CELLS["private_enrollment_national"]["2024"]
        assert rows["employees"]["total"] == 139_441_077
        assert rows["offer_percent"]["total"] == 85.1
        assert rows["enrolled_percent"]["total"] == 55.3
        enrolled = 139_441_077 * 0.851 * 0.553
        by_hand = enrolled * (
            0.587 * (8_486 - 1_789)
            + 0.237 * (24_540 - 7_216)
            + 0.176 * (16_931 - 4_707)
        )
        assert totals["2024"] == pytest.approx(by_hand, rel=1e-12)
        assert totals["2024"] == pytest.approx(668.6e9, rel=5e-4)
        assert totals["2025"] == pytest.approx(714.4e9, rel=5e-4)
        for year in ("2024", "2025"):
            shares = _CELLS["private_enrollment_national"][year]["tier_share_percent"]
            assert sum(shares[tier]["total"] for tier in _CELLS["tiers"]) == (
                pytest.approx(100.0)
            )


# --- the employer premium -------------------------------------------------------


class TestEmployerPremium:
    def test_weighted_total_over_every_policyholder_is_the_anchor(self) -> None:
        result = _run(_realistic_rows(), weights=np.linspace(50, 5_000, 400))
        summary = us_esi_premiums_summary(result)
        assert summary["anchor_universe_employer_total"] == pytest.approx(
            ANCHOR, rel=1e-12
        )
        # The retiree policyholders are priced, so the column is the employed
        # policyholders' part of the anchor, not all of it.
        share = summary["employed_share_of_anchor_universe"]
        assert 0 < share < 1
        assert _column_total(result) == pytest.approx(ANCHOR * share, rel=1e-12)
        assert summary["other_policyholder_employer_total"] == pytest.approx(
            ANCHOR * (1 - share), rel=1e-9
        )

    def test_without_other_policyholders_the_column_is_the_whole_anchor(self) -> None:
        rows = [{"NOW_HIPAID": 1}, {"NOW_HIPAID": 2}, dict(_NO_COVERAGE)]
        assert _column_total(_run(rows)) == pytest.approx(ANCHOR, rel=1e-12)

    def test_a_priced_retiree_takes_their_share_out_of_the_column(self) -> None:
        # A worker and a retiree whose former employer pays the whole premium.
        # The retiree has no employer class, so they take California's
        # all-sizes private cell; the worker takes the 50-or-more cell.
        retiree = {"NOW_HIPAID": 1, "PEMLR": 5, "PEIO1COW": 0, "NOEMP": 0}
        alone = _values(_run([{"NOW_HIPAID": 1}]), EMPLOYER)
        result = _run([{"NOW_HIPAID": 1}, retiree])
        together = _values(result, EMPLOYER)
        worker = _private("single", "premium", 6, "50plus")
        retired = _private("single", "premium", 6, "total")
        assert alone[0] == pytest.approx(ANCHOR)
        assert together[1] == 0
        assert together[0] == pytest.approx(ANCHOR * worker / (worker + retired))
        summary = us_esi_premiums_summary(result)
        assert summary["other_policyholder_employer_total"] == pytest.approx(
            ANCHOR * retired / (worker + retired)
        )
        assert summary["weighted_other_policyholders_with_employer_share"] == 1

    def test_a_non_employed_policyholder_keeps_the_cell_of_a_reported_employer(
        self,
    ) -> None:
        # Unemployed, last job with a State government in Texas, small NOEMP:
        # the State-government division cell, whatever the firm size.
        former = {"NOW_HIPAID": 1, "PEMLR": 4, "PEIO1COW": 2, "NOEMP": 1}
        result = _run([{"NOW_HIPAID": 1}, {**former, "state_fips": 48}])
        summary = us_esi_premiums_summary(result)
        published = _CELLS["public_division_2024"]["single"]["premium"]["rows"][
            "West South Central"
        ]["state"]
        aged = published * 9_025 / 8_486
        assert summary["other_policyholder_employer_total"] / _column_total(
            result
        ) == pytest.approx(aged / _private("single", "premium", 6, "50plus"))

    def test_payment_status_sets_the_share_of_the_cell(self) -> None:
        rows = [{"NOW_HIPAID": code} for code in (1, 2, 3)]
        employer = _values(_run(rows), EMPLOYER)
        premium = _private("single", "premium", 6, "50plus")
        paid = _private("single", "employee_contribution", 6, "50plus")
        # The published average contribution counts the 8.7% who pay nothing.
        paying = paid / (1 - 0.087)
        assert _no_contribution("single", "50plus") == 0.087
        assert employer[2] == 0
        assert employer[0] / employer[1] == pytest.approx(premium / (premium - paying))
        # One scale factor: both are the same multiple of their raw share.
        assert employer[0] / premium == pytest.approx(employer[1] / (premium - paying))

    @pytest.mark.parametrize("tier_code", [1, 2, 3])
    @pytest.mark.parametrize(("noemp", "size"), [(1, "lt50"), (4, "50plus")])
    @pytest.mark.parametrize("state", [6, 36, 48])
    def test_the_published_mix_reproduces_the_published_employer_mean(
        self, tier_code, noemp, size, state
    ) -> None:
        tier = esi._TIER_BY_CODE[tier_code]
        share = _no_contribution(tier, size)
        cell = {
            "NOW_GRPFTYP2": tier_code,
            "NOW_GRPFTYP": 1 if tier_code in (1, 2) else 2,
            "NOEMP": noemp,
            "state_fips": state,
        }
        # MEPS-IC's own mix: `share` of enrollees pay nothing, the rest pay.
        result = _run(
            [{**cell, "NOW_HIPAID": 1}, {**cell, "NOW_HIPAID": 2}],
            weights=[share, 1 - share],
        )
        summary = us_esi_premiums_summary(result)
        assert summary["raw_over_published_employer_mean"] == pytest.approx(1.0)
        published = _private(tier, "premium", state, size) - esi._private_cell(
            _CELLS, tier, "employee_contribution", f"{state:02d}", size
        )
        modeled = _column_total(result) / summary["scale_factor"]
        assert modeled == pytest.approx(published)

    def test_every_cell_reconciles_under_the_published_mix(self) -> None:
        """Exhaustive: every tier x State x size private cell and every
        tier x division x column government cell.

        For each cell, the no-contribution share of enrollees paying nothing
        and the rest paying the conditional contribution average the cell's
        premium less its average contribution. A suppressed contribution cell
        reconciles to its fallback value, since AHRQ published none.
        """

        rows = []
        tiers = ((1, 1), (2, 1), (3, 2))  # NOW_GRPFTYP2, NOW_GRPFTYP
        for tier_code, grpftyp in tiers:
            for state in _STATES:
                # Private by size (NOEMP 0, 1, 3), State and local government.
                for sector, noemp in ((4, 0), (4, 1), (4, 3), (2, 0), (3, 0), (1, 0)):
                    for hipaid in (1, 2):
                        rows.append(
                            {
                                "NOW_GRPFTYP2": tier_code,
                                "NOW_GRPFTYP": grpftyp,
                                "NOW_HIPAID": hipaid,
                                "PEIO1COW": sector,
                                "NOEMP": noemp,
                                "state_fips": state,
                            }
                        )
        person = esi._person_with_state(_frame(rows))
        codes, raw, premium, contribution = esi._person_raw_shares(person)
        _, _, share = esi._cell_values(codes, _CELLS)
        pays_all, pays_some = raw[0::2], raw[1::2]
        assert (codes.hipaid[0::2] == 1).all() and (codes.hipaid[1::2] == 2).all()
        unpaid = share[0::2]
        modeled = unpaid * pays_all + (1 - unpaid) * pays_some
        published = premium[0::2] - contribution[0::2]
        assert len(modeled) == 3 * 51 * 6
        assert (pays_some > 0).all() and (pays_some < pays_all).all()
        np.testing.assert_allclose(modeled, published, rtol=1e-12)

    def test_the_unconditional_contribution_would_overstate_the_cell_mean(self) -> None:
        # The national under-50 single-coverage cell: premium $9,034, average
        # contribution $1,924, 35.5% of enrollees pay nothing. Subtracting the
        # average from every payer gives $7,793, above the published $7,110.
        rows = _CELLS["private_state_2025"]["single"]
        premium = rows["premium"]["rows"]["US"]["lt50"]
        paid = rows["employee_contribution"]["rows"]["US"]["lt50"]
        share = _no_contribution("single", "lt50")
        assert (premium, paid, share) == (9_034, 1_924, 0.355)
        unconditional = share * premium + (1 - share) * (premium - paid)
        conditional = share * premium + (1 - share) * (premium - paid / (1 - share))
        assert unconditional == pytest.approx(7_793.02)
        assert conditional == pytest.approx(premium - paid) == pytest.approx(7_110)

    def test_only_employed_policyholders_with_an_employer_carry_a_premium(self) -> None:
        rows = [
            {},  # the universe
            dict(_NO_COVERAGE),  # dependent or uncovered
            {"NOW_OWNGRP": 0, "NOW_HIPAID": 0, "NOW_GRPFTYP": 0, "NOW_GRPFTYP2": 0},
            {"PEMLR": 5, "PEIO1COW": 0},  # retiree policyholder
            {"PEMLR": 3},  # on layoff
            {"PEMLR": 4},  # looking
            {"PEMLR": 6},  # disabled
            {"PEIO1COW": 7},  # self-employed, unincorporated
            {"PEIO1COW": 8},  # without pay
            {"PEMLR": 2},  # employed, absent
            {"PEIO1COW": 6},  # self-employed, incorporated
        ]
        employer = _values(_run(rows), EMPLOYER)
        assert (employer[[0, 9, 10]] > 0).all()
        assert (employer[1:9] == 0).all()

    @pytest.mark.parametrize(
        ("grpftyp", "grpftyp2", "tier"),
        [(1, 1, "family"), (1, 2, "employee_plus_one"), (2, 3, "single")],
    )
    def test_tier_selects_the_cell(self, grpftyp, grpftyp2, tier) -> None:
        rows = [
            {"NOW_HIPAID": 1},
            {"NOW_HIPAID": 1, "NOW_GRPFTYP": grpftyp, "NOW_GRPFTYP2": grpftyp2},
        ]
        employer = _values(_run(rows), EMPLOYER)
        assert employer[1] / employer[0] == pytest.approx(
            _private(tier, "premium", 6, "50plus")
            / _private("single", "premium", 6, "50plus")
        )

    @pytest.mark.parametrize(
        ("noemp", "size"),
        [(0, "total"), (1, "lt50"), (2, "lt50"), (3, "50plus"), (5, "50plus")],
    )
    def test_employer_size_and_state_select_the_private_cell(self, noemp, size) -> None:
        rows = [{"NOW_HIPAID": 1}, {"NOW_HIPAID": 1, "NOEMP": noemp, "state_fips": 36}]
        employer = _values(_run(rows), EMPLOYER)
        assert employer[1] / employer[0] == pytest.approx(
            _private("single", "premium", 36, size)
            / _private("single", "premium", 6, "50plus")
        )

    @pytest.mark.parametrize(
        ("sector", "column"),
        [(1, "all_state_and_local"), (2, "state"), (3, "all_state_and_local")],
    )
    def test_government_employers_take_the_aged_division_cell(
        self, sector, column
    ) -> None:
        # Texas is West South Central; NOEMP must not matter for government.
        rows = [
            {"NOW_HIPAID": 1},
            {"NOW_HIPAID": 1, "PEIO1COW": sector, "state_fips": 48, "NOEMP": 1},
        ]
        employer = _values(_run(rows), EMPLOYER)
        assert _CELLS["state_census_division"]["48"] == "West South Central"
        published = _CELLS["public_division_2024"]["single"]["premium"]["rows"][
            "West South Central"
        ][column]
        aged = published * 9_025 / 8_486
        assert employer[1] / employer[0] == pytest.approx(
            aged / _private("single", "premium", 6, "50plus")
        )

    def test_a_suppressed_cell_takes_the_national_cell_at_the_state_level(self) -> None:
        # Alaska family small-firm employee contribution is suppressed.
        family = {"NOW_GRPFTYP": 1, "NOW_GRPFTYP2": 1, "state_fips": 2, "NOEMP": 1}
        rows = [{**family, "NOW_HIPAID": 1}, {**family, "NOW_HIPAID": 2}]
        employer = _values(_run(rows), EMPLOYER)
        contributions = _CELLS["private_state_2025"]["family"]["employee_contribution"][
            "rows"
        ]
        assert contributions["02"]["lt50"] is None
        fallback = (
            contributions["US"]["lt50"]
            * contributions["02"]["total"]
            / contributions["US"]["total"]
        )
        premium = _private("family", "premium", 2, "lt50")
        paying = fallback / (1 - _no_contribution("family", "lt50"))
        assert employer[1] / employer[0] == pytest.approx((premium - paying) / premium)

    def test_the_assignment_does_not_depend_on_the_seed(self) -> None:
        rows = _realistic_rows(120)
        first, second = _run(rows, seed=1), _run(rows, seed=2)
        assert np.array_equal(_values(first, EMPLOYER), _values(second, EMPLOYER))

    def test_state_may_already_sit_on_the_person_table(self) -> None:
        rows = _realistic_rows(60)
        on_household = with_us_esi_premium_inputs(
            _frame(rows), seed=0, time_period=TIME_PERIOD
        )
        on_person = with_us_esi_premium_inputs(
            _frame(rows, state_on_household=False), seed=0, time_period=TIME_PERIOD
        )
        assert np.array_equal(
            _values(on_household, EMPLOYER), _values(on_person, EMPLOYER)
        )

    @pytest.mark.parametrize("year", [2023, 2024, 2025])
    def test_each_pinned_year_scales_to_its_own_anchor(self, year) -> None:
        result = _run(_realistic_rows(60), time_period=year)
        total = us_esi_premiums_summary(result)["anchor_universe_employer_total"]
        assert total == pytest.approx(
            esi.EMPLOYER_PREMIUM_ANCHOR["values"][str(year)], rel=1e-12
        )


class TestRefusals:
    @pytest.mark.parametrize(
        "column", [c for c in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS]
    )
    def test_a_missing_source_column_is_source_unavailable(self, column) -> None:
        frame = _frame(_realistic_rows(40), state_on_household=False)
        frame = frame.replace_tables(
            person=frame.table("person").drop(columns=[column])
        )
        with pytest.raises(SourceRuntimeError, match="source-unavailable"):
            with_us_esi_premium_inputs(frame, seed=0, time_period=TIME_PERIOD)

    @pytest.mark.parametrize("column", ["NOW_OWNGRP", "NOW_HIPAID", "PEMLR", "NOEMP"])
    def test_a_pooled_nan_is_never_defaulted(self, column) -> None:
        frame = _frame(_realistic_rows(40))
        person = frame.table("person")
        person[column] = person[column].astype(float)
        person.loc[3, column] = np.nan
        frame = frame.replace_tables(person=person)
        with pytest.raises(SourceRuntimeError, match="missing or non-integer"):
            with_us_esi_premium_inputs(frame, seed=0, time_period=TIME_PERIOD)

    @pytest.mark.parametrize(
        ("column", "value"),
        [("NOW_OWNGRP", 3), ("NOW_HIPAID", 4), ("NOW_GRPFTYP2", 4), ("NOEMP", 7)],
    )
    def test_a_code_outside_the_census_codebook_is_refused(self, column, value) -> None:
        with pytest.raises(SourceRuntimeError, match="outside the Census codebook"):
            _run([{}, {column: value}])

    @pytest.mark.parametrize(
        ("row", "violation"),
        [
            ({"NOW_HIPAID": 0}, "policyholder_without_payment_status"),
            ({"NOW_GRPFTYP2": 0}, "policyholder_without_tier"),
            ({**_NO_COVERAGE, "NOW_HIPAID": 2}, "non_policyholder_with_payment"),
            ({**_NO_COVERAGE, "NOW_GRPFTYP2": 3}, "non_policyholder_with_tier"),
            ({"NOW_GRPFTYP": 1, "NOW_GRPFTYP2": 3}, "grpftyp_disagrees"),
        ],
    )
    def test_the_census_universe_relations_are_enforced(self, row, violation) -> None:
        with pytest.raises(SourceRuntimeError, match=violation):
            _run([{}, row])

    @pytest.mark.parametrize(
        "other",
        [
            dict(_NO_COVERAGE),
            # A priced retiree does not give the column any mass to scale.
            {"NOW_HIPAID": 1, "PEMLR": 5, "PEIO1COW": 0},
        ],
    )
    def test_a_frame_with_no_employer_paid_mass_cannot_be_scaled(self, other) -> None:
        with pytest.raises(SourceRuntimeError, match="no weighted employer-paid"):
            _run([{"NOW_HIPAID": 3}, other])

    @pytest.mark.parametrize("year", [2022, 2026, 2030])
    def test_an_unpinned_build_year_is_refused(self, year) -> None:
        # The pinned BEA workbook column covers 2023 to 2025.
        with pytest.raises(
            SourceRuntimeError, match=f"no BEA NIPA 7.8 line 17 anchor for {year}"
        ):
            _run([{}], time_period=year)

    def test_an_unknown_state_is_refused(self) -> None:
        with pytest.raises(SourceRuntimeError, match="State FIPS 72"):
            _run([{}, {"state_fips": 72}])


# --- idempotence and support clones -----------------------------------------------


def _cloned(frame: Frame) -> Frame:
    """Two support clones of every person at half weight, same source identity."""

    person = frame.table("person")
    doubled = pd.concat([person, person], ignore_index=True)
    count = len(person)
    doubled["person_id"] = np.arange(1, 2 * count + 1)
    for column, offset in (
        ("person_household_id", 0),
        ("person_tax_unit_id", 1_000_000),
        ("person_spm_unit_id", 2_000_000),
        ("person_family_id", 3_000_000),
        ("person_marital_unit_id", 4_000_000),
    ):
        doubled[column] = np.arange(1, 2 * count + 1) + offset
    ids = np.arange(1, 2 * count + 1, dtype="int64")
    household = pd.concat(
        [frame.table("household"), frame.table("household")], ignore_index=True
    )
    household["household_id"] = ids
    weights = np.tile(frame.weights_for("household").values / 2.0, 2)
    return Frame(
        {
            "person": doubled,
            "household": household,
            "tax_unit": pd.DataFrame({"tax_unit_id": ids + 1_000_000}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids + 2_000_000}),
            "family": pd.DataFrame({"family_id": ids + 3_000_000}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids + 4_000_000}),
        },
        US_SCHEMA,
        {"household": Weights(values=weights, kind=WeightKind.DESIGN)},
    )


class TestIdempotenceAndClones:
    def test_a_frame_that_carries_the_inputs_passes_through_untouched(self) -> None:
        once = _run(_realistic_rows())
        twice = with_us_esi_premium_inputs(once, seed=99, time_period=TIME_PERIOD)
        assert twice is once

    def test_support_clones_conserve_mass_and_agree(self) -> None:
        once = _run(_realistic_rows(), weights=np.linspace(10, 900, 400))
        cloned = _cloned(once)
        assert us_esi_premiums_signal_gate(cloned).passed
        for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS:
            assert _weights(cloned) @ _values(cloned, column) == pytest.approx(
                _weights(once) @ _values(once, column), rel=1e-12
            )
        assert us_esi_premiums_anchor_gate(cloned, time_period=TIME_PERIOD).passed

    def test_a_preexisting_surface_that_fails_the_gate_is_refused(self) -> None:
        once = _run(_realistic_rows())
        person = once.table("person")
        holder = int(np.flatnonzero(person[EMPLOYER].to_numpy() > 0)[0])
        person.loc[holder, EMPLOYER] *= 2
        once = once.replace_tables(person=person)
        with pytest.raises(SourceRuntimeError, match="fail the signal gate"):
            with_us_esi_premium_inputs(once, seed=0, time_period=TIME_PERIOD)


# --- the stage signal gate --------------------------------------------------------


class TestSignalGate:
    def _staged(self) -> Frame:
        return _run(_realistic_rows(), weights=np.linspace(10, 900, 400))

    def test_passes_on_a_staged_frame_and_reports_the_lineage(self) -> None:
        gate = us_esi_premiums_signal_gate(self._staged())
        assert gate.passed, gate.failures
        details = gate.details
        column = details["employer_premium_total"]
        assert details["source_columns_missing"] == []
        assert details["anchor_universe_employer_total"] == pytest.approx(
            ANCHOR, rel=1e-12
        )
        assert column == pytest.approx(
            ANCHOR * details["employed_share_of_anchor_universe"], rel=1e-12
        )
        assert details["scale_factor"] == pytest.approx(
            ANCHOR / details["raw_anchor_universe_total"]
        )
        assert details["scale_factor_spread"] <= 1e-9 * details["scale_factor"]
        assert details["cells_sha256"] == esi._CELLS_SHA256
        assert details["anchor"]["series"] == "B4923C"
        assert details["cross_check"]["row"].startswith("Employer Contribution")
        assert sum(details["employer_premium_by_tier"].values()) == pytest.approx(
            column
        )
        assert sum(details["employer_premium_by_sector"].values()) == pytest.approx(
            column
        )
        json.dumps(dict(details))  # the base summary serializes it

    @pytest.mark.parametrize("column", US_ESI_PREMIUMS_OUTPUT_COLUMNS)
    def test_a_missing_column_fails(self, column) -> None:
        frame = self._staged()
        frame = frame.replace_tables(
            person=frame.table("person").drop(columns=[column])
        )
        gate = us_esi_premiums_signal_gate(frame)
        assert not gate.passed
        assert gate.failures == (f"person column missing: {column}.",)

    @pytest.mark.parametrize("column", US_ESI_PREMIUMS_OUTPUT_COLUMNS)
    def test_a_zero_mass_column_fails(self, column) -> None:
        frame = self._staged()
        frame = frame.with_columns("person", **{column: 0.0})
        gate = us_esi_premiums_signal_gate(frame)
        assert not gate.passed
        assert any("constant column" in failure for failure in gate.failures)

    def _fails_with(self, mutate, match: str) -> None:
        frame = self._staged()
        person = frame.table("person")
        mutate(person)
        gate = us_esi_premiums_signal_gate(frame.replace_tables(person=person))
        assert not gate.passed
        assert any(match in failure for failure in gate.failures), gate.failures

    def test_a_premium_outside_the_universe_fails(self) -> None:
        def mutate(person):
            outsider = int(np.flatnonzero(person["NOW_OWNGRP"].to_numpy() == 2)[0])
            person.loc[outsider, EMPLOYER] = 9_000.0

        self._fails_with(mutate, "outside employed policyholders")

    def test_a_premium_where_the_employer_pays_none_fails(self) -> None:
        frame = _run(_realistic_rows() + [{"NOW_HIPAID": 3}])
        person = frame.table("person")
        person.loc[400, EMPLOYER] = 5_000.0
        frame = frame.replace_tables(person=person)
        gate = us_esi_premiums_signal_gate(frame)
        assert any("employer pays none" in failure for failure in gate.failures)

    def test_a_value_that_is_not_the_common_cell_multiple_fails(self) -> None:
        def mutate(person):
            holder = int(np.flatnonzero(person[EMPLOYER].to_numpy() > 0)[0])
            person.loc[holder, EMPLOYER] *= 1.01

        self._fails_with(mutate, "not one common multiple")

    def test_a_negative_value_fails(self) -> None:
        self._fails_with(
            lambda person: person.__setitem__(EMPLOYER, -person[EMPLOYER]),
            "negative value",
        )

    def test_clone_disagreement_fails(self) -> None:
        cloned = _cloned(self._staged())
        person = cloned.table("person")
        holder = int(np.flatnonzero(person[EMPLOYER].to_numpy() > 0)[0])
        person.loc[holder, EMPLOYER] = 0.0
        cloned = cloned.replace_tables(person=person)
        gate = us_esi_premiums_signal_gate(cloned)
        assert any("support-clone disagreement" in f for f in gate.failures)

    def test_an_implausible_positive_share_fails(self) -> None:
        gate = us_esi_premiums_signal_gate(_run([{} for _ in range(50)]))
        assert any("positive share" in failure for failure in gate.failures)

    @staticmethod
    def _scaled_cells(factor: float) -> dict:
        scaled = json.loads(json.dumps(_CELLS))
        for tier in scaled["tiers"]:
            for measure in ("premium", "employee_contribution"):
                for row in scaled["private_state_2025"][tier][measure]["rows"].values():
                    for size in ("total", "lt50", "50plus"):
                        if row[size] is not None:
                            row[size] *= factor
                for row in scaled["public_division_2024"][tier][measure][
                    "rows"
                ].values():
                    for column in row:
                        row[column] *= factor
        return scaled

    def test_a_unit_error_in_the_cells_cannot_hide_behind_the_scale_factor(
        self, monkeypatch
    ) -> None:
        # Dollars read as hundreds of dollars.
        broken = self._scaled_cells(0.01)
        monkeypatch.setattr(esi, "load_meps_ic_esi_premium_cells", lambda: broken)
        frame = _run(_realistic_rows())
        total = us_esi_premiums_summary(frame)["anchor_universe_employer_total"]
        assert total == pytest.approx(ANCHOR)  # the scale factor hid the level
        gate = us_esi_premiums_signal_gate(frame)
        assert any("units are broken" in f for f in gate.failures)

    def test_a_level_error_inside_the_band_is_outside_this_gates_reach(
        self, monkeypatch
    ) -> None:
        # The documented limit: every cell 20% low still averages inside the
        # raw-mean band, the scale factor absorbs it, and this gate passes. A
        # re-pinned table is reviewed against the PDFs, not caught here.
        low = self._scaled_cells(0.8)
        monkeypatch.setattr(esi, "load_meps_ic_esi_premium_cells", lambda: low)
        gate = us_esi_premiums_signal_gate(_run(_realistic_rows()))
        assert gate.passed, gate.failures
        low_band, high_band = esi._RAW_MEAN_BAND
        mean = gate.details["raw_employer_share_mean_per_positive_person"]
        assert low_band <= mean <= high_band

    @pytest.mark.parametrize(
        "column",
        [c for c in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS if c != "state_fips"],
    )
    def test_a_frame_without_a_raw_column_cannot_be_certified(self, column) -> None:
        frame = self._staged()
        frame = frame.replace_tables(
            person=frame.table("person").drop(columns=[column])
        )
        gate = us_esi_premiums_signal_gate(frame)
        assert not gate.passed
        assert gate.details["source_columns_missing"] == [column]
        assert any("assignment provenance incomplete" in f for f in gate.failures)
        assert "scale_factor" not in gate.details

    def test_a_misassignment_cannot_pass_by_dropping_a_raw_column(self) -> None:
        # Reverse the premium vector: the weighted total is unchanged, the
        # people who carry it are wrong. With the raw columns the gate names
        # the misassignment; with one dropped it still fails, on provenance.
        frame = _run(_realistic_rows())  # unit weights: the total is preserved
        person = frame.table("person")
        before = person[EMPLOYER].sum()
        person[EMPLOYER] = person[EMPLOYER].to_numpy()[::-1].copy()
        frame = frame.replace_tables(person=person)
        assert person[EMPLOYER].sum() == pytest.approx(before)
        with_raw = us_esi_premiums_signal_gate(frame)
        assert not with_raw.passed
        assert any("outside employed policyholders" in f for f in with_raw.failures)
        person.drop(columns=["NOEMP"], inplace=True)
        frame = frame.replace_tables(person=person)
        without = us_esi_premiums_signal_gate(frame)
        assert not without.passed
        assert any("assignment provenance incomplete" in f for f in without.failures)
        anchor = us_esi_premiums_anchor_gate(frame, time_period=TIME_PERIOD)
        assert not anchor.passed
        assert any("assignment provenance incomplete" in f for f in anchor.failures)


# --- the release anchor gate --------------------------------------------------------


class TestAnchorGate:
    def _export(self, *, weight_scale: float = 1.0) -> Frame:
        """A calibrated export: the staged people at rescaled weights."""

        frame = _run(_realistic_rows(), weights=np.linspace(10, 900, 400))
        return _reweighted(frame, frame.weights_for("household").values * weight_scale)

    @pytest.mark.parametrize("scale", [0.951, 1.0, 1.049])
    def test_passes_inside_the_stated_tolerance(self, scale) -> None:
        gate = us_esi_premiums_anchor_gate(
            self._export(weight_scale=scale), time_period=TIME_PERIOD
        )
        assert gate.passed, gate.failures
        assert gate.details["relative_error"] == pytest.approx(scale - 1.0)
        assert gate.details["anchor_value"] == ANCHOR
        assert gate.details["relative_tolerance"] == esi.ANCHOR_RELATIVE_TOLERANCE

    @pytest.mark.parametrize("scale", [0.94, 1.06])
    def test_fails_outside_the_stated_tolerance(self, scale) -> None:
        gate = us_esi_premiums_anchor_gate(
            self._export(weight_scale=scale), time_period=TIME_PERIOD
        )
        assert not gate.passed
        assert any("from BEA NIPA 7.8 line 17" in f for f in gate.failures)

    def test_the_verdict_is_over_every_policyholder_not_the_column(self) -> None:
        gate = us_esi_premiums_anchor_gate(self._export(), time_period=TIME_PERIOD)
        details = gate.details
        assert details["anchor_universe_employer_total"] == pytest.approx(ANCHOR)
        assert details["employer_premium_total"] < ANCHOR
        assert details["employer_premium_total"] + details[
            "other_policyholder_employer_total"
        ] == pytest.approx(ANCHOR)
        assert details["employer_premium_total"] == pytest.approx(
            ANCHOR * details["employed_share_of_anchor_universe"]
        )

    def test_reweighting_workers_against_other_policyholders_is_red(self) -> None:
        # Calibration that keeps the column's total but piles weight onto
        # retiree policyholders moves the anchor-universe total and the split.
        frame = _run(_realistic_rows(), weights=np.full(400, 100.0))
        person = frame.table("person")
        retiree = (person["PEMLR"].to_numpy() == 5) & (
            person["NOW_OWNGRP"].to_numpy() == 1
        )
        weights = np.where(retiree, 500.0, 100.0)
        gate = us_esi_premiums_anchor_gate(
            _reweighted(frame, weights), time_period=TIME_PERIOD
        )
        assert gate.details["employer_premium_total"] == pytest.approx(
            _column_total(frame)
        )
        assert not gate.passed
        assert any("from BEA NIPA 7.8 line 17" in f for f in gate.failures)
        assert any("employed policyholders carry" in f for f in gate.failures)

    def test_the_cross_checks_are_recorded_not_gated(self) -> None:
        gate = us_esi_premiums_anchor_gate(self._export(), time_period=TIME_PERIOD)
        assert gate.passed, gate.failures
        # NHE's estimate of the same concept is 7.2% above BEA's for 2024, so
        # a release scaled to NHE would fail this gate.
        assert gate.details["cross_check_ratio"] == pytest.approx(ANCHOR / NHE)
        assert NHE / ANCHOR - 1 > esi.ANCHOR_RELATIVE_TOLERANCE
        active = gate.details["private_active_cross_check"]
        assert active["meps_ic_private_active_employer_total"] == pytest.approx(
            668.6e9, rel=5e-4
        )
        assert active["ratio"] == pytest.approx(
            active["employer_premium_private_sector"] / 668.6e9, rel=5e-4
        )

    @pytest.mark.parametrize("column", US_ESI_PREMIUMS_OUTPUT_COLUMNS)
    def test_an_absent_column_is_red(self, column) -> None:
        frame = self._export()
        frame = frame.replace_tables(
            person=frame.table("person").drop(columns=[column])
        )
        gate = us_esi_premiums_anchor_gate(frame, time_period=TIME_PERIOD)
        assert not gate.passed
        assert gate.failures == (f"person column missing: {column}.",)

    @pytest.mark.parametrize("column", US_ESI_PREMIUMS_OUTPUT_COLUMNS)
    def test_a_zero_mass_column_is_red(self, column) -> None:
        frame = self._export()
        frame = frame.with_columns("person", **{column: 0.0})
        gate = us_esi_premiums_anchor_gate(frame, time_period=TIME_PERIOD)
        assert not gate.passed
        assert f"{column}: zero weighted mass." in gate.failures

    @pytest.mark.parametrize(
        "column",
        [c for c in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS if c != "state_fips"],
    )
    def test_an_export_without_a_raw_column_is_red(self, column) -> None:
        # The anchor counts every policyholder, so the gate cannot grade a
        # frame that no longer says who they are.
        frame = self._export()
        frame = frame.replace_tables(
            person=frame.table("person").drop(columns=[column])
        )
        gate = us_esi_premiums_anchor_gate(frame, time_period=TIME_PERIOD)
        assert not gate.passed
        assert any("assignment provenance incomplete" in f for f in gate.failures)
        assert "anchor_universe_employer_total" not in gate.details

    def test_a_frame_without_the_household_state_fails_both_gates(self) -> None:
        # State sits on the household table; without it no cell can be read.
        frame = self._export()
        frame = frame.replace_tables(
            household=frame.table("household").drop(columns=["state_fips"])
        )
        for gate in (
            us_esi_premiums_signal_gate(frame),
            us_esi_premiums_anchor_gate(frame, time_period=TIME_PERIOD),
        ):
            assert not gate.passed
            assert any(
                "assignment provenance incomplete" in f and "state_fips" in f
                for f in gate.failures
            )

    @pytest.mark.parametrize("year", [2022, 2031])
    def test_a_year_without_an_anchor_is_red(self, year) -> None:
        gate = us_esi_premiums_anchor_gate(self._export(), time_period=year)
        assert not gate.passed
        assert any(
            f"no BEA NIPA 7.8 line 17 anchor for {year}" in f for f in gate.failures
        )

    def test_details_serialize_for_the_release_evidence_file(self) -> None:
        gate = us_esi_premiums_anchor_gate(self._export(), time_period=TIME_PERIOD)
        payload = json.loads(json.dumps(dict(gate.details)))
        assert payload["anchor"]["sha256"] == esi.EMPLOYER_PREMIUM_ANCHOR["sha256"]
        assert payload["anchor"]["values"]["2024"] == ANCHOR
        assert payload["cross_check"]["values"]["2024"] == NHE


class TestAnchorUniversePremiums:
    """The values BEA's national calibration target sums (microcosm#2345)."""

    @pytest.mark.parametrize("reweight", [False, True])
    def test_the_weighted_sum_is_the_total_the_gate_reports(self, reweight) -> None:
        frame = _run(_realistic_rows(), weights=np.linspace(10, 900, 400))
        if reweight:
            # A calibrated export: weights with no relation to the design's.
            weights = np.random.default_rng(0).lognormal(5.0, 1.5, 400)
            frame = _reweighted(frame, weights)
        total = float(_weights(frame) @ us_esi_anchor_universe_premiums(frame))
        gate = us_esi_premiums_anchor_gate(frame, time_period=TIME_PERIOD)
        assert total == pytest.approx(
            gate.details["anchor_universe_employer_total"], rel=1e-12
        )
        if not reweight:
            assert total == pytest.approx(ANCHOR)

    def test_the_values_do_not_depend_on_the_weights(self) -> None:
        # So the total is linear in the weights, as a target's must be.
        frame = _run(_realistic_rows(), weights=np.linspace(10, 900, 400))
        np.testing.assert_array_equal(
            us_esi_anchor_universe_premiums(_reweighted(frame, np.arange(400.0) + 1)),
            us_esi_anchor_universe_premiums(frame),
        )

    def test_every_policyholder_counts_and_no_one_else(self) -> None:
        frame = _run(
            [
                {},  # employed policyholder
                {"PEMLR": 5, "PEIO1COW": 0, "NOEMP": 0},  # retired policyholder
                {"NOW_HIPAID": 3},  # the employer pays none
                _NO_COVERAGE,
            ]
        )
        values = us_esi_anchor_universe_premiums(frame)
        column = _values(frame, EMPLOYER)
        assert values[0] == pytest.approx(column[0], rel=1e-12)
        assert values[1] > 0 and column[1] == 0
        assert list(values[2:]) == [0.0, 0.0]

    def test_a_frame_with_no_priced_policyholder_sums_to_zero(self) -> None:
        frame = _frame([_NO_COVERAGE, {"NOW_HIPAID": 3}])
        frame = frame.with_columns("person", **{EMPLOYER: 0.0})
        assert list(us_esi_anchor_universe_premiums(frame)) == [0.0, 0.0]

    def test_a_frame_with_no_employed_policyholder_has_no_scale(self) -> None:
        # A household batch can hold a retiree's policy and no worker's.
        frame = _frame([{"PEMLR": 5, "PEIO1COW": 0, "NOEMP": 0}, _NO_COVERAGE])
        frame = frame.with_columns("person", **{EMPLOYER: 0.0})
        with pytest.raises(SourceRuntimeError, match="scale factor"):
            us_esi_anchor_universe_premiums(frame)
        with pytest.raises(SourceRuntimeError, match="scale factor"):
            us_esi_anchor_scale_factor(frame)
        # As a part of a file, it takes the file's factor.
        whole = us_esi_anchor_universe_premiums(frame, scale_factor=2.0)
        half = us_esi_anchor_universe_premiums(frame, scale_factor=1.0)
        assert half[0] > 0 and half[1] == 0
        assert list(whole) == list(2.0 * half)

    def test_a_files_own_factor_changes_no_value(self) -> None:
        frame = _run(_realistic_rows(), weights=np.linspace(10, 900, 400))
        np.testing.assert_array_equal(
            us_esi_anchor_universe_premiums(
                frame, scale_factor=us_esi_anchor_scale_factor(frame)
            ),
            us_esi_anchor_universe_premiums(frame),
        )

    def test_the_missing_columns_are_the_ones_the_total_reads(self) -> None:
        needed = (EMPLOYER, *US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS)
        assert us_esi_anchor_missing_columns([*needed, "age"]) == ()
        assert us_esi_anchor_missing_columns(["age"]) == needed
        assert us_esi_anchor_missing_columns(needed[1:]) == (EMPLOYER,)

    @pytest.mark.parametrize(
        "column",
        [
            EMPLOYER,
            *(c for c in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS if c != "state_fips"),
        ],
    )
    def test_a_frame_without_a_column_is_refused(self, column) -> None:
        frame = _run(_realistic_rows())
        frame = frame.replace_tables(
            person=frame.table("person").drop(columns=[column])
        )
        with pytest.raises(SourceRuntimeError, match=column):
            us_esi_anchor_universe_premiums(frame)


class TestOperatorBoundary:
    def test_a_raw_source_frame_that_carries_the_outputs_is_refused(self) -> None:
        from microcosm.build.us_runtime.operator_boundary import (
            PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES,
            assert_operator_free_source_frame,
        )

        assert PRE_ASSEMBLY_OPERATOR_OUTPUT_FAMILIES["esi_premiums"] == {
            "person": frozenset(US_ESI_PREMIUMS_OUTPUT_COLUMNS)
        }
        assert_operator_free_source_frame(_frame(_realistic_rows(40)), label="raw")
        with pytest.raises(ValueError, match="esi_premiums:person="):
            assert_operator_free_source_frame(_run(_realistic_rows(40)), label="raw")


#: Committed reports of the re-pins after microcosm#454, oldest first, in one
#: ordered list: a re-pin that keeps the feed's rows can follow one that
#: changes them. Together they carry the three banked B4923C facts from the
#: #454 feed to the pinned one. Each entry is the kind of re-pin, its report
#: and, for a re-pin that adds rows, what it adds.
#:
#: ``"keeps"``: the re-pin kept every row of the feed before it. Its report is
#: a row-by-row comparison
#: (``experiments/us-feed-agi-age-labels/compare_feeds.py``), with ``None``
#: when it adds no row, or else the committed listing of its added rows
#: (``experiments/us-feed-ed-fsa/list_added_rows.py``), the one source they
#: must all come from and the record-set namespace they must all sit in. The
#: namespace is declared rather than read from the source, because a source's
#: record sets need not sit in a namespace of its name (``bea`` rows sit in
#: ``bea_nipa.`` and ``bea_regional.``).
#:
#: ``"changes"``: the re-pin dropped or changed rows of the feed before it, so
#: it cannot be followed row by row. Its report lists the B4923C rows of the
#: feed before it and of the feed after it
#: (``experiments/us-feed-13294b93/list_anchor_rows.py``), and
#: ``_follow_row_changing_repin_report`` holds both lists to the banked rows.
_KEEPS_ROWS = "keeps"
_CHANGES_ROWS = "changes"
_LATER_REPIN_REPORTS: tuple[tuple[str, str, tuple[str, str, str] | None], ...] = (
    # microcosm#1343: three dimension values relabelled, nothing else.
    (_KEEPS_ROWS, "experiments/us-feed-agi-age-labels/compare.json", None),
    # microcosm#1074: Federal Student Aid's loan portfolio tables added, 461
    # rows from the six packages/ed_fsa packages; nothing else.
    (
        _KEEPS_ROWS,
        "experiments/us-feed-ed-fsa/compare.json",
        ("experiments/us-feed-ed-fsa/added_rows.json", "ed_fsa", "ed_fsa."),
    ),
    # microcosm#1760: the re-pin to Chronicle 13294b93 (chronicle#451 and the
    # vintage review of chronicle#449) drops, restates and adds rows.
    (_CHANGES_ROWS, "experiments/us-feed-13294b93/anchor_rows.json", None),
    # microcosm#1760: the re-pin to Chronicle e24e290e (chronicle#461) adds the
    # Historic Table 2 US charitable rows and moves the record-set hash of the
    # other US rows of that file.
    (_CHANGES_ROWS, "experiments/us-feed-e24e290e/anchor_rows.json", None),
    # microcosm#1760: the move of the SOI state, US and district rows to tax
    # year 2023, at the same Chronicle commit, swaps the TY2022 rows of those
    # files for their TY2023 rows.
    (_CHANGES_ROWS, "experiments/us-feed-e24e290e-ty2023/anchor_rows.json", None),
    # microcosm#1528: Census Vintage 2025 state population by age group, 816
    # rows from the one census_pep package, added at the same Chronicle commit
    # by the merge of the two scopes; nothing else. (On main the same rows
    # joined the 13294b93 feed: experiments/us-feed-census-age-bands, a feed
    # this chain no longer passes.)
    (
        _KEEPS_ROWS,
        "experiments/us-feed-e24e290e-census-age-bands/compare.json",
        (
            "experiments/us-feed-e24e290e-census-age-bands/added_rows.json",
            "census_pep",
            "census_pep.v2025.cy2024.state_resident_population_age_bands.",
        ),
    ),
    # microcosm#1760: the re-pin to Chronicle 00151520 (chronicle#463, #472,
    # #473) adds the Table 1.4 all-returns lines of tax years 2020 to 2023 and
    # 54 fenced record sets of four other sources, and moves the record-set
    # hash of the Table 1.4 rows.
    (_CHANGES_ROWS, "experiments/us-feed-00151520/anchor_rows.json", None),
    # microcosm#1731: the district targets add, at the same Chronicle commit,
    # the district file's AGI classes from $100,000 up (irs_soi) and the ACS
    # district age and households tables (census_acs), 18,348 rows. Every row
    # of the feed before stays byte for byte, but the added rows come from two
    # sources, so the report lists the B4923C rows of both feeds.
    (
        _CHANGES_ROWS,
        "experiments/us-feed-00151520-district-targets/anchor_rows.json",
        None,
    ),
    # microcosm#2147: the re-pin to Chronicle b3e7b412 (chronicle#464, #474,
    # #497) adds seven Table 1.4 all-returns lines of tax years 2020 to 2023
    # and the national age 0 row, and moves the record-set hash of the Table
    # 1.4 and national age rows.
    (_CHANGES_ROWS, "experiments/us-feed-b3e7b412/anchor_rows.json", None),
    # microcosm#297 adds only ACS S1501 state attainment rows for ages 25 and up.
    (
        _KEEPS_ROWS,
        "experiments/us-feed-s1501-297/compare.json",
        (
            "experiments/us-feed-s1501-297/added_rows.json",
            "census_acs",
            "census_acs.acs1_2024.s1501.state_attainment_25_plus.",
        ),
    ),
    # microcosm#2307: the re-pin to Chronicle 54378082 (chronicle#505, #506)
    # adds 900 IRS rows from three tables, and moves the record-set hash of
    # those tables' other rows.
    (_CHANGES_ROWS, "experiments/us-feed-54378082/anchor_rows.json", None),
)
#: The row fields a re-pin that keeps rows may change: labels, and the
#: record-set hash that covers the labels.
_LABEL_AND_HASH_FIELDS = (
    "dimension_value_labels/",
    "layout/groupby_value_label",
    "layout/record_set_spec_hash",
)


def _follow_later_repin_report(
    later: dict,
    *,
    feed_sha256: str,
    feed_rows: int,
    anchor_record_sets: set[str],
    added: dict | None = None,
    declared_source: str | None = None,
    declared_namespace: str | None = None,
    label: str = "report",
) -> tuple[str, int]:
    """Check one later re-pin report against the feed before it.

    The report must start at ``feed_sha256``, keep every key of the feed before
    it, change only labels and ``record_set_spec_hash`` and leave the B4923C
    record sets alone. It may add rows only when ``added`` lists exactly the
    keys it adds and every one of them comes from ``declared_source``, outside
    the B4923C record sets, in a record set whose id starts with
    ``declared_namespace``. Returns the new feed's digest and row count.
    """

    rows = later["rows"]
    assert later["feeds"]["old"]["sha256"] == feed_sha256, (
        label,
        "starts from another feed",
    )
    assert rows["old_rows"] == feed_rows, (label, "an old feed of another size")
    assert rows["keys_only_in_old"] == [], (label, "drops rows")
    for field, counts in rows["changed_fields"].items():
        assert field.startswith(_LABEL_AND_HASH_FIELDS), (
            label,
            "changes more than labels",
            field,
        )
        assert anchor_record_sets.isdisjoint(counts["by_record_set"]), (
            label,
            "changes a B4923C record set",
            field,
        )
    added_keys = rows["keys_only_in_new"]
    if added is None:
        assert added_keys == [], (label, "adds rows without declaring them")
    else:
        assert declared_source, (label, "declares added rows without a source")
        assert declared_namespace, (label, "declares added rows without a namespace")
        assert added["new_feed"]["sha256"] == later["feeds"]["new"]["sha256"], (
            label,
            "a listing of another feed",
        )
        listed = {row["aggregate_fact_key"]: row for row in added["rows"]}
        assert len(listed) == len(added["rows"]), (label, "an added key twice")
        assert set(listed) == set(added_keys), (label, "added keys differ")
        sources = {row["source_name"] for row in listed.values()}
        assert sources == {declared_source}, (
            label,
            "an added row from another source",
            sources,
        )
        assert anchor_record_sets.isdisjoint(
            row["record_set_id"] for row in listed.values()
        ), (label, "an added row in a B4923C record set")
        outside = sorted(
            row["record_set_id"]
            for row in listed.values()
            if not row["record_set_id"].startswith(declared_namespace)
        )
        assert outside == [], (
            label,
            "an added row outside the namespace",
            declared_namespace,
            outside,
        )
    assert rows["new_rows"] == rows["old_rows"] + len(added_keys), (
        label,
        "a new row count that does not add up",
    )
    return later["feeds"]["new"]["sha256"], rows["new_rows"]


#: The fields of a B4923C row that a re-pin which changes rows must keep.
_ANCHOR_ROW_FIELDS = ("period", "value", "source_sha256")


def _follow_row_changing_repin_report(
    report: dict,
    *,
    feed_sha256: str,
    feed_rows: int,
    banked_rows: dict[str, dict],
    label: str = "report",
) -> tuple[str, int]:
    """Check the B4923C rows of a re-pin that drops or changes other rows.

    The report must start at ``feed_sha256``. The feed before the re-pin and
    the feed after it must each hold one row for each B4923C record set and
    no other row there, with the period, value and source file of
    ``banked_rows``. Returns the new feed's digest and row count.
    """

    feeds = report["feeds"]
    assert feeds["old"]["sha256"] == feed_sha256, (label, "starts from another feed")
    assert feeds["old"]["rows"] == feed_rows, (label, "an old feed of another size")
    assert set(report["anchor_record_sets"]) == set(banked_rows), (
        label,
        "lists other record sets",
    )
    for side in ("old", "new"):
        rows = report["rows"][side]
        by_record_set = {row["record_set_id"]: row for row in rows}
        assert len(by_record_set) == len(rows), (label, side, "a record set twice")
        assert set(by_record_set) == set(banked_rows), (
            label,
            side,
            "not one row for each B4923C record set",
        )
        for record_set, banked in banked_rows.items():
            for field in _ANCHOR_ROW_FIELDS:
                assert by_record_set[record_set][field] == banked[field], (
                    label,
                    side,
                    "a B4923C row differs from the banked row",
                    record_set,
                    field,
                )
    return feeds["new"]["sha256"], feeds["new"]["rows"]


def _row_changing_refusals() -> list[tuple[str, object, str]]:
    """Reports that ``_follow_row_changing_repin_report`` must refuse.

    Each case names the check that must refuse it. The cases of one row run
    for each side of the report and for each of the three rows, so a check
    that reads one side, or only the first or the last row, lets one through.
    """

    cases: list[tuple[str, object, str]] = [
        (
            "wrong-base",
            lambda r: r["feeds"]["old"].update(sha256="other"),
            "starts from another feed",
        ),
        (
            "wrong-base-sorts-first",
            lambda r: r["feeds"]["old"].update(sha256="aaa"),
            "starts from another feed",
        ),
        (
            "old-row-count",
            lambda r: r["feeds"]["old"].update(rows=11),
            "an old feed of another size",
        ),
        (
            "old-row-count-short",
            lambda r: r["feeds"]["old"].update(rows=9),
            "an old feed of another size",
        ),
        (
            "record-set-list-short",
            lambda r: r["anchor_record_sets"].pop(1),
            "lists other record sets",
        ),
        (
            "record-set-list-extra",
            lambda r: r["anchor_record_sets"].append(
                "bea_nipa.cy2024.total_wages_salaries"
            ),
            "lists other record sets",
        ),
    ]
    for side in ("old", "new"):
        cases.append(
            (
                f"{side}-row-of-another-record-set",
                lambda r, side=side: r["rows"][side].insert(
                    1,
                    {
                        **r["rows"][side][0],
                        "record_set_id": "bea_nipa.cy2024.total_wages_salaries",
                    },
                ),
                "not one row for each B4923C record set",
            )
        )
        for index in range(3):
            cases += [
                (
                    f"{side}-row-{index}-missing",
                    lambda r, side=side, index=index: r["rows"][side].pop(index),
                    "not one row for each B4923C record set",
                ),
                (
                    f"{side}-row-{index}-twice",
                    lambda r, side=side, index=index: r["rows"][side].append(
                        dict(r["rows"][side][index])
                    ),
                    "a record set twice",
                ),
            ]
            for field, value in (
                ("value", -1),
                ("period", {"type": "calendar_year", "value": 1999}),
                ("source_sha256", "another-file"),
            ):
                cases.append(
                    (
                        f"{side}-row-{index}-{field}",
                        lambda r, side=side, index=index, field=field, value=value: r[
                            "rows"
                        ][side][index].update({field: value}),
                        "a B4923C row differs from the banked row",
                    )
                )
    return cases


class TestAnchorFeedCheck:
    @staticmethod
    def _facts(values: dict[int, object]) -> list[dict]:
        return [
            {
                "layout": {
                    "record_set_id": f"bea_nipa.cy{year}.private_group_health_insurance"
                },
                "value": value,
            }
            for year, value in values.items()
        ] + [{"layout": {"record_set_id": "bea_nipa.cy2024.total_wages_salaries"}}]

    def test_the_banked_series_matches_the_anchor(self) -> None:
        values = {
            int(year): value
            for year, value in esi.EMPLOYER_PREMIUM_ANCHOR["values"].items()
        }
        assert values == {
            2023: 923_195_000_000,
            2024: 977_034_000_000,
            2025: 1_027_929_000_000,
        }
        assert esi.us_esi_premiums_anchor_feed_mismatches(self._facts(values)) == []

    def test_the_committed_feed_pin_banks_the_anchor(self) -> None:
        """The pinned feed's three added facts are the stage's anchor values.

        The feed itself is too large for the repository, so this reads the
        committed row-by-row report of the re-pin that added them, then the
        committed report of every later re-pin, in order
        (``_LATER_REPIN_REPORTS``). Each report must start from the feed
        before it. The report of a re-pin that kept the feed's rows must keep
        every key, change no value, leave the three B4923C record sets alone
        and add rows only from its declared source
        (``_follow_later_repin_report``). A re-pin that drops or changes rows
        has a committed report of the three B4923C rows before and after it:
        both sides must be the banked rows
        (``_follow_row_changing_repin_report``). The last report must end at
        the pin.
        Changing the anchor without re-pinning the feed, or the reverse, fails
        here and not only at a release preflight.
        """

        report = json.loads(
            (
                _REPOSITORY_ROOT / "experiments/us-esi-454/feed-repin/value_diff.json"
            ).read_text()
        )
        pin = json.loads(
            files("microcosm.build.us").joinpath("chronicle_feed.json").read_text()
        )
        assert report["previous_rows_missing"] == 0
        assert report["previous_rows_changed"] == 0
        added = report["rows_added"]
        assert len(added) == 3
        assert {str(row["period"]["value"]): row["value"] for row in added} == dict(
            esi.EMPLOYER_PREMIUM_ANCHOR["values"]
        )
        template = esi.EMPLOYER_PREMIUM_ANCHOR["feed_record_set"]
        anchor_record_sets = {
            template.format(year=year) for year in esi.EMPLOYER_PREMIUM_ANCHOR["values"]
        }
        assert {row["record_set_id"] for row in added} == anchor_record_sets

        feed_sha256 = report["new"]["sha256"]
        feed_rows = report["new"]["rows"]
        banked_rows = {
            row["record_set_id"]: {field: row[field] for field in _ANCHOR_ROW_FIELDS}
            for row in added
        }
        for kind, report_path, additions in _LATER_REPIN_REPORTS:
            later = json.loads((_REPOSITORY_ROOT / report_path).read_text())
            if kind == _CHANGES_ROWS:
                assert additions is None, report_path
                feed_sha256, feed_rows = _follow_row_changing_repin_report(
                    later,
                    feed_sha256=feed_sha256,
                    feed_rows=feed_rows,
                    banked_rows=banked_rows,
                    label=report_path,
                )
                continue
            assert kind == _KEEPS_ROWS, (report_path, kind)
            later_added, declared_source, declared_namespace = None, None, None
            if additions is not None:
                added_path, declared_source, declared_namespace = additions
                later_added = json.loads((_REPOSITORY_ROOT / added_path).read_text())
            feed_sha256, feed_rows = _follow_later_repin_report(
                later,
                feed_sha256=feed_sha256,
                feed_rows=feed_rows,
                anchor_record_sets=anchor_record_sets,
                added=later_added,
                declared_source=declared_source,
                declared_namespace=declared_namespace,
                label=report_path,
            )
        assert feed_sha256 == pin["facts_sha256"]
        assert feed_rows == pin["fact_row_count"]
        assert {row["source_sha256"] for row in added} == {
            esi.EMPLOYER_PREMIUM_ANCHOR["sha256"]
        }
        # The same rows, as facts, satisfy the release tool's check.
        facts = [
            {"layout": {"record_set_id": row["record_set_id"]}, "value": row["value"]}
            for row in added
        ]
        assert esi.us_esi_premiums_anchor_feed_mismatches(facts) == []

    @staticmethod
    def _later_report(*, added_keys: list[str], changed_fields: dict | None = None):
        return {
            "feeds": {"old": {"sha256": "old"}, "new": {"sha256": "new"}},
            "rows": {
                "old_rows": 10,
                "new_rows": 10 + len(added_keys),
                "keys_only_in_old": [],
                "keys_only_in_new": added_keys,
                "changed_fields": changed_fields or {},
            },
        }

    @staticmethod
    def _added(rows: list[tuple[str, str, str]]) -> dict:
        return {
            "new_feed": {"sha256": "new"},
            "rows": [
                {"aggregate_fact_key": key, "source_name": source, "record_set_id": rs}
                for key, source, rs in rows
            ],
        }

    #: The pin test's three B4923C record sets, one for each year of the
    #: banked series. Each anchor case below runs once for each of them, so a
    #: check that reads only some of the three lets one of those cases
    #: through.
    _ANCHORS = {
        "bea_nipa.cy2023.private_group_health_insurance",
        "bea_nipa.cy2024.private_group_health_insurance",
        "bea_nipa.cy2025.private_group_health_insurance",
    }

    def test_a_later_report_may_add_rows_from_its_declared_source(self) -> None:
        later = self._later_report(
            added_keys=["k1", "k2"],
            changed_fields={
                "layout/record_set_spec_hash": {"rows": 1, "by_record_set": {"x": 1}}
            },
        )
        added = self._added(
            [("k1", "ed_fsa", "ed_fsa.a"), ("k2", "ed_fsa", "ed_fsa.b")]
        )
        assert _follow_later_repin_report(
            later,
            feed_sha256="old",
            feed_rows=10,
            anchor_record_sets=self._ANCHORS,
            added=added,
            declared_source="ed_fsa",
            declared_namespace="ed_fsa.",
        ) == ("new", 12)

    def test_a_later_report_may_relabel_rows_and_add_none(self) -> None:
        # As microcosm#1343's re-pin did: label changes in two dimensions, in
        # different record sets, with a group-by label and record-set hash
        # change in each record set, and no added row.
        later = self._later_report(
            added_keys=[],
            changed_fields={
                "dimension_value_labels/age/85_plus": {
                    "rows": 1,
                    "by_record_set": {"x": 1},
                },
                "dimension_value_labels/us:statutes/26/62#adjusted_gross_income/all": {
                    "rows": 1,
                    "by_record_set": {"y": 1},
                },
                "layout/groupby_value_label": {
                    "rows": 2,
                    "by_record_set": {"x": 1, "y": 1},
                },
                "layout/record_set_spec_hash": {
                    "rows": 3,
                    "by_record_set": {"x": 2, "y": 1},
                },
            },
        )
        assert _follow_later_repin_report(
            later,
            feed_sha256="old",
            feed_rows=10,
            anchor_record_sets=self._ANCHORS,
        ) == ("new", 10)

    def test_a_later_report_may_add_rows_from_a_source_with_its_own_namespace(
        self,
    ) -> None:
        # A source whose namespace is not its name and a dot, a row that
        # shares the anchors' namespace outside their record sets, and a new
        # feed with its own digest.
        later = self._later_report(added_keys=["k1"])
        later["feeds"]["new"]["sha256"] = "newer"
        added = self._added([("k1", "bea", "bea_nipa.cy2024.total_wages_salaries")])
        added["new_feed"]["sha256"] = "newer"
        assert _follow_later_repin_report(
            later,
            feed_sha256="old",
            feed_rows=10,
            anchor_record_sets=self._ANCHORS,
            added=added,
            declared_source="bea",
            declared_namespace="bea_nipa.",
        ) == ("newer", 11)

    # Each refusing case below names the check that must refuse it, so a check
    # moved ahead of another fails the case it takes over. A check that reads
    # only the first entry of a list or a mapping, or only the last, lets
    # through each case whose comment puts its bad entry between two good
    # ones.
    @pytest.mark.parametrize(
        (
            "added_keys",
            "added_rows",
            "declared_source",
            "declared_namespace",
            "refusal",
        ),
        [
            # Rows added with no declaration.
            (["k1"], None, None, None, "adds rows without declaring them"),
            # A row from a source the re-pin did not declare, between two rows
            # from the declared source.
            (
                ["k1", "k2", "k3"],
                [
                    ("k1", "ed_fsa", "ed_fsa.a"),
                    ("k2", "irs_soi", "x"),
                    ("k3", "ed_fsa", "ed_fsa.b"),
                ],
                "ed_fsa",
                "ed_fsa.",
                "an added row from another source",
            ),
            # The listing misses a key the report adds.
            (
                ["k1", "k2"],
                [("k1", "ed_fsa", "ed_fsa.a")],
                "ed_fsa",
                "ed_fsa.",
                "added keys differ",
            ),
            # The listing names a key the report does not add.
            (
                ["k1"],
                [("k1", "ed_fsa", "ed_fsa.a"), ("k9", "ed_fsa", "ed_fsa.b")],
                "ed_fsa",
                "ed_fsa.",
                "added keys differ",
            ),
            # A declared row in a B4923C anchor record set, which also sits
            # outside the declared namespace, between two rows that sit inside
            # it: one case for each anchor.
            *(
                (
                    ["k1", "k2", "k3"],
                    [
                        ("k1", "ed_fsa", "ed_fsa.a"),
                        ("k2", "ed_fsa", anchor),
                        ("k3", "ed_fsa", "ed_fsa.b"),
                    ],
                    "ed_fsa",
                    "ed_fsa.",
                    "an added row in a B4923C record set",
                )
                for anchor in sorted(_ANCHORS)
            ),
            # A listing with no declared source.
            (
                ["k1"],
                [("k1", "ed_fsa", "ed_fsa.a")],
                None,
                "ed_fsa.",
                "declares added rows without a source",
            ),
            # A row the listing labels with the declared source, in a record
            # set outside the declared namespace, between two rows inside it.
            (
                ["k1", "k2", "k3"],
                [
                    ("k1", "ed_fsa", "ed_fsa.a"),
                    ("k2", "ed_fsa", "irs_soi.ty2023.table_1_4"),
                    ("k3", "ed_fsa", "ed_fsa.b"),
                ],
                "ed_fsa",
                "ed_fsa.",
                "an added row outside the namespace",
            ),
            # A row in a record set that contains the declared namespace but
            # does not start with it.
            (
                ["k1"],
                [("k1", "ed_fsa", "x.ed_fsa.a")],
                "ed_fsa",
                "ed_fsa.",
                "an added row outside the namespace",
            ),
            # A listing with no declared namespace.
            (
                ["k1"],
                [("k1", "ed_fsa", "ed_fsa.a")],
                "ed_fsa",
                None,
                "declares added rows without a namespace",
            ),
        ],
        ids=[
            "undeclared-additions",
            "other-source",
            "listing-short",
            "listing-extra",
            "anchor-record-set-cy2023",
            "anchor-record-set-cy2024",
            "anchor-record-set-cy2025",
            "no-source",
            "outside-namespace",
            "namespace-not-leading",
            "no-namespace",
        ],
    )
    def test_a_later_report_refuses_rows_added_outside_its_declaration(
        self, added_keys, added_rows, declared_source, declared_namespace, refusal
    ) -> None:
        later = self._later_report(added_keys=added_keys)
        added = None if added_rows is None else self._added(added_rows)
        with pytest.raises(AssertionError, match=refusal):
            _follow_later_repin_report(
                later,
                feed_sha256="old",
                feed_rows=10,
                anchor_record_sets=self._ANCHORS,
                added=added,
                declared_source=declared_source,
                declared_namespace=declared_namespace,
            )

    @pytest.mark.parametrize(
        ("mutate", "refusal"),
        [
            # A listing made from a feed other than the report's new feed.
            (
                lambda a: a["new_feed"].update(sha256="other"),
                "a listing of another feed",
            ),
            # A listing whose digest sorts before the report's new feed.
            (
                lambda a: a["new_feed"].update(sha256="aaa"),
                "a listing of another feed",
            ),
            # A listing that names one added key twice.
            (lambda a: a["rows"].append(dict(a["rows"][0])), "an added key twice"),
        ],
        ids=[
            "listing-other-feed",
            "listing-other-feed-sorts-first",
            "listing-repeats-key",
        ],
    )
    def test_a_later_report_refuses_a_listing_it_cannot_follow(
        self, mutate, refusal
    ) -> None:
        added = self._added([("k1", "ed_fsa", "ed_fsa.a")])
        mutate(added)
        with pytest.raises(AssertionError, match=refusal):
            _follow_later_repin_report(
                self._later_report(added_keys=["k1"]),
                feed_sha256="old",
                feed_rows=10,
                anchor_record_sets=self._ANCHORS,
                added=added,
                declared_source="ed_fsa",
                declared_namespace="ed_fsa.",
            )

    @pytest.mark.parametrize(
        ("mutate", "refusal"),
        [
            (lambda r: r["rows"].update(keys_only_in_old=["k0"]), "drops rows"),
            (
                lambda r: r["rows"].update(new_rows=r["rows"]["new_rows"] + 1),
                "a new row count that does not add up",
            ),
            # A new row count one short. The four checks of a feed's digest or
            # row count each have a case above the expected value and one below
            # it.
            (
                lambda r: r["rows"].update(new_rows=r["rows"]["new_rows"] - 1),
                "a new row count that does not add up",
            ),
            # A value change, between a hash change and a label change.
            (
                lambda r: r["rows"]["changed_fields"].update(
                    {
                        "layout/record_set_spec_hash": {
                            "rows": 1,
                            "by_record_set": {"x": 1},
                        },
                        "value": {"rows": 1, "by_record_set": {"x": 1}},
                        "dimension_value_labels/age/85_plus": {
                            "rows": 1,
                            "by_record_set": {"x": 1},
                        },
                    }
                ),
                "changes more than labels",
            ),
            (
                lambda r: r["feeds"]["old"].update(sha256="other"),
                "starts from another feed",
            ),
            # An old feed whose digest sorts before the expected one.
            (
                lambda r: r["feeds"]["old"].update(sha256="aaa"),
                "starts from another feed",
            ),
            # An old feed of another size, with a new count that still adds up.
            (
                lambda r: r["rows"].update(old_rows=11, new_rows=12),
                "an old feed of another size",
            ),
            # An old feed one row short, with a new count that still adds up.
            (
                lambda r: r["rows"].update(old_rows=9, new_rows=10),
                "an old feed of another size",
            ),
            # A label change in a B4923C record set, between two record sets
            # outside the anchors, in the second of three changed fields: one
            # case for each anchor, which the default argument binds.
            *(
                (
                    lambda r, anchor=anchor: r["rows"]["changed_fields"].update(
                        {
                            "layout/record_set_spec_hash": {
                                "rows": 1,
                                "by_record_set": {"x": 1},
                            },
                            "layout/groupby_value_label": {
                                "rows": 3,
                                "by_record_set": {"x": 1, anchor: 1, "z": 1},
                            },
                            "dimension_value_labels/age/85_plus": {
                                "rows": 1,
                                "by_record_set": {"z": 1},
                            },
                        }
                    ),
                    "changes a B4923C record set",
                )
                for anchor in sorted(_ANCHORS)
            ),
            # A hash change, then a dimension label change, in a B4923C record
            # set, between two record sets outside the anchors, in the second
            # of three changed fields: one case for each anchor and field,
            # which the default arguments bind.
            *(
                (
                    lambda r, fields=fields, anchor=anchor: r["rows"][
                        "changed_fields"
                    ].update(
                        {
                            fields[0]: {"rows": 1, "by_record_set": {"x": 1}},
                            fields[1]: {
                                "rows": 3,
                                "by_record_set": {"x": 1, anchor: 1, "z": 1},
                            },
                            fields[2]: {"rows": 1, "by_record_set": {"z": 1}},
                        }
                    ),
                    "changes a B4923C record set",
                )
                for anchor in sorted(_ANCHORS)
                for fields in (
                    (
                        "layout/groupby_value_label",
                        "layout/record_set_spec_hash",
                        "dimension_value_labels/age/85_plus",
                    ),
                    (
                        "layout/record_set_spec_hash",
                        "dimension_value_labels/age/85_plus",
                        "layout/groupby_value_label",
                    ),
                )
            ),
        ],
        ids=[
            "dropped-row",
            "row-count",
            "row-count-short",
            "value-change",
            "wrong-base",
            "wrong-base-sorts-first",
            "old-row-count",
            "old-row-count-short",
            "anchor-label-cy2023",
            "anchor-label-cy2024",
            "anchor-label-cy2025",
            "anchor-hash-cy2023",
            "anchor-dimension-label-cy2023",
            "anchor-hash-cy2024",
            "anchor-dimension-label-cy2024",
            "anchor-hash-cy2025",
            "anchor-dimension-label-cy2025",
        ],
    )
    def test_a_later_report_still_refuses_dropped_or_changed_rows(
        self, mutate, refusal
    ) -> None:
        later = self._later_report(added_keys=["k1"])
        mutate(later)
        with pytest.raises(AssertionError, match=refusal):
            _follow_later_repin_report(
                later,
                feed_sha256="old",
                feed_rows=10,
                anchor_record_sets=self._ANCHORS,
                added=self._added([("k1", "ed_fsa", "ed_fsa.a")]),
                declared_source="ed_fsa",
                declared_namespace="ed_fsa.",
            )

    @classmethod
    def _banked_rows(cls) -> dict[str, dict]:
        return {
            record_set: {
                "period": {"type": "calendar_year", "value": 2023 + index},
                "value": 100 + index,
                "source_sha256": "bea-file",
            }
            for index, record_set in enumerate(sorted(cls._ANCHORS))
        }

    @classmethod
    def _row_changing_report(cls) -> dict:
        def rows() -> list[dict]:
            return [
                {"record_set_id": record_set, **row}
                for record_set, row in cls._banked_rows().items()
            ]

        return {
            "anchor_record_sets": sorted(cls._ANCHORS),
            "feeds": {
                "old": {"sha256": "old", "rows": 10},
                "new": {"sha256": "new", "rows": 25},
            },
            "rows": {"old": rows(), "new": rows()},
        }

    def test_a_row_changing_report_carries_the_banked_rows(self) -> None:
        # Such a re-pin drops and adds other rows: the new count is its own.
        assert _follow_row_changing_repin_report(
            self._row_changing_report(),
            feed_sha256="old",
            feed_rows=10,
            banked_rows=self._banked_rows(),
        ) == ("new", 25)

    @pytest.mark.parametrize(
        ("mutate", "refusal"),
        [case[1:] for case in _row_changing_refusals()],
        ids=[case[0] for case in _row_changing_refusals()],
    )
    def test_a_row_changing_report_refuses_what_it_cannot_follow(
        self, mutate, refusal
    ) -> None:
        report = self._row_changing_report()
        mutate(report)
        with pytest.raises(AssertionError, match=refusal):
            _follow_row_changing_repin_report(
                report,
                feed_sha256="old",
                feed_rows=10,
                banked_rows=self._banked_rows(),
            )

    def test_a_missing_repeated_or_different_fact_is_named(self) -> None:
        facts = self._facts({2023: 923_195_000_000, 2024: 1_002_920_000_000})
        facts += self._facts({2023: 923_195_000_000})[:1]
        problems = esi.us_esi_premiums_anchor_feed_mismatches(facts)
        assert len(problems) == 3
        assert any("cy2023" in p and "2 facts" in p for p in problems)
        assert any("cy2024" in p and "1002920000000" in p for p in problems)
        assert any("cy2025" in p and "no fact" in p for p in problems)


class TestUnassignedRefusal:
    def test_a_staged_frame_and_a_frame_without_the_columns_pass(self) -> None:
        refuse_unassigned_us_esi_premiums(_run(_realistic_rows(60)), consumer="t")
        refuse_unassigned_us_esi_premiums(_frame(_realistic_rows(60)), consumer="t")

    @pytest.mark.parametrize("column", US_ESI_PREMIUMS_OUTPUT_COLUMNS)
    def test_a_null_on_any_row_is_refused(self, column) -> None:
        # ACS-spine rows pooled beside an ASEC donor carry no assignment.
        frame = _run(_realistic_rows(60))
        person = frame.table("person")
        person.loc[[3, 4], column] = np.nan
        frame = frame.replace_tables(person=person)
        with pytest.raises(SourceRuntimeError, match="never filled") as error:
            refuse_unassigned_us_esi_premiums(frame, consumer="ACS local release")
        assert "ACS local release" in str(error.value)
        assert f"'{column}': 2" in str(error.value)


# --- properties and the differential reference ------------------------------------


@st.composite
def _person_rows(draw) -> dict:
    owner = draw(st.sampled_from([0, 1, 1, 2]))
    if owner == 1:
        tier = draw(st.sampled_from([1, 2, 3]))
        coverage = {
            "NOW_HIPAID": draw(st.sampled_from([1, 2, 2, 3])),
            "NOW_GRPFTYP2": tier,
            "NOW_GRPFTYP": 1 if tier in (1, 2) else 2,
        }
    else:
        coverage = {"NOW_HIPAID": 0, "NOW_GRPFTYP2": 0, "NOW_GRPFTYP": 0}
    return {
        "NOW_OWNGRP": owner,
        **coverage,
        "PEMLR": draw(st.sampled_from([0, 1, 1, 1, 2, 3, 4, 5, 6, 7])),
        "NOEMP": draw(st.integers(0, 6)),
        "PEIO1COW": draw(st.sampled_from([0, 1, 2, 3, 4, 4, 4, 5, 6, 7, 8])),
        "state_fips": draw(st.sampled_from(_STATES)),
    }


@st.composite
def _populations(draw):
    rows = draw(st.lists(_person_rows(), min_size=1, max_size=40))
    # At least one person with employer-paid mass, so the frame can be scaled.
    rows.append(
        {
            "NOW_HIPAID": draw(st.sampled_from([1, 2])),
            "state_fips": draw(st.sampled_from(_STATES)),
            "PEIO1COW": draw(st.sampled_from([1, 2, 3, 4, 5, 6])),
        }
    )
    weights = draw(
        st.lists(
            st.floats(0.25, 9_000.0, allow_nan=False),
            min_size=len(rows),
            max_size=len(rows),
        )
    )
    return rows, weights


def _reference(rows: list[dict], weights: list[float]) -> list[float]:
    """A scalar restatement of the declared rules, one person at a time."""

    tiers = {1: "family", 2: "employee_plus_one", 3: "single"}
    raw: list[float] = []
    in_column: list[bool] = []
    for partial in rows:
        row = {**_BASE_ROW, **partial}
        holder = row["NOW_OWNGRP"] == 1
        in_universe = (
            holder and row["PEMLR"] in (1, 2) and row["PEIO1COW"] in (1, 2, 3, 4, 5, 6)
        )
        size = (
            "total"
            if row["NOEMP"] == 0
            else "lt50"
            if row["NOEMP"] in (1, 2)
            else "50plus"
        )
        share = 0.0
        if holder and row["NOW_HIPAID"] in (1, 2):
            tier = tiers[row["NOW_GRPFTYP2"]]
            state = f"{row['state_fips']:02d}"
            government = row["PEIO1COW"] in (1, 2, 3)
            # No employer class: the State's all-sizes private cell.
            cell_size = size if row["PEIO1COW"] in (4, 5, 6) else "total"
            cell = {}
            for measure in ("premium", "employee_contribution"):
                private = _CELLS["private_state_2025"][tier][measure]["rows"]
                if government:
                    division = _CELLS["state_census_division"][state]
                    column = "state" if row["PEIO1COW"] == 2 else "all_state_and_local"
                    value = (
                        _CELLS["public_division_2024"][tier][measure]["rows"][division][
                            column
                        ]
                        * private["US"]["total"]
                        / _CELLS["private_national_2024"][tier][measure]["total"]
                    )
                else:
                    value = private[state][cell_size]
                    if value is None:
                        value = (
                            private["US"][cell_size]
                            * private[state]["total"]
                            / private["US"]["total"]
                        )
                cell[measure] = value
            unpaid = (
                _CELLS["no_contribution_share_2025"][tier][
                    "50plus" if government else cell_size
                ]
                / 100.0
            )
            share = (
                cell["premium"]
                if row["NOW_HIPAID"] == 1
                else max(
                    cell["premium"] - cell["employee_contribution"] / (1.0 - unpaid),
                    0.0,
                )
            )
        raw.append(share)
        in_column.append(in_universe)
    # One factor over every policyholder; only the column's people keep it.
    total = sum(weight * share for weight, share in zip(weights, raw, strict=True))
    return [
        share * ANCHOR / total if keep else 0.0
        for share, keep in zip(raw, in_column, strict=True)
    ]


_PROPERTY_SETTINGS = settings(
    max_examples=120,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


@_PROPERTY_SETTINGS
@given(_populations(), st.integers(0, 2**31 - 1))
def test_stage_agrees_with_the_scalar_reference(population, seed) -> None:
    rows, weights = population
    result = _run(rows, weights=weights, seed=seed)
    np.testing.assert_allclose(
        _values(result, EMPLOYER), _reference(rows, weights), rtol=1e-11
    )


@_PROPERTY_SETTINGS
@given(_populations(), st.integers(0, 2**31 - 1))
def test_conservation_bounds_and_structural_zeros(population, seed) -> None:
    rows, weights = population
    result = _run(rows, weights=weights, seed=seed)
    person = result.table("person")
    employer = _values(result, EMPLOYER)
    summary = us_esi_premiums_summary(result)
    assert summary["anchor_universe_employer_total"] == pytest.approx(ANCHOR, rel=1e-11)
    assert _weights(result) @ employer == pytest.approx(
        ANCHOR * summary["employed_share_of_anchor_universe"], rel=1e-11
    )
    assert _weights(result) @ employer <= ANCHOR * (1 + 1e-11)
    assert np.isfinite(employer).all()
    assert (employer >= 0).all()
    universe = (
        person["NOW_OWNGRP"].eq(1)
        & person["PEMLR"].isin([1, 2])
        & person["PEIO1COW"].isin([1, 2, 3, 4, 5, 6])
    ).to_numpy()
    assert (employer[~universe] == 0).all()
    assert (employer[universe & person["NOW_HIPAID"].eq(3).to_numpy()] == 0).all()
    assert (employer[universe & person["NOW_HIPAID"].isin([1, 2]).to_numpy()] > 0).all()
    for key in (
        "nonfinite_rows",
        "negative_rows",
        "clone_disagreement_source_persons",
        "employer_premium_outside_universe_rows",
        "employer_premium_where_employer_pays_none_rows",
        "employer_premium_without_raw_share_rows",
    ):
        assert summary[key] == 0, key
    assert summary["scale_factor_spread"] <= 1e-9 * summary["scale_factor"]


@_PROPERTY_SETTINGS
@given(_populations(), st.data())
def test_the_calibration_target_sums_to_the_gates_total_at_any_weights(
    population, data
) -> None:
    """microcosm#2345: the target and the gate can't measure two totals."""
    rows, weights = population
    staged = _run(rows, weights=weights)
    calibrated = data.draw(
        st.lists(
            st.floats(0.25, 9_000.0, allow_nan=False),
            min_size=len(rows),
            max_size=len(rows),
        )
    )
    values = us_esi_anchor_universe_premiums(staged)
    frame = _reweighted(staged, np.asarray(calibrated))
    assert float(_weights(frame) @ values) == pytest.approx(
        us_esi_premiums_summary(frame)["anchor_universe_employer_total"], rel=1e-9
    )


@_PROPERTY_SETTINGS
@given(_populations(), st.randoms(use_true_random=False))
def test_row_order_does_not_change_anyone(population, random) -> None:
    rows, weights = population
    keyed = [
        {**row, "person_id": index + 1, "source_household_id": index + 1}
        for index, row in enumerate(rows)
    ]
    order = list(range(len(keyed)))
    random.shuffle(order)
    straight = _run(keyed, weights=weights, seed=3).table("person")
    shuffled = _run(
        [keyed[index] for index in order],
        weights=[weights[index] for index in order],
        seed=3,
    ).table("person")
    straight = straight.set_index("person_id").sort_index()
    shuffled = shuffled.set_index("person_id").sort_index()
    np.testing.assert_allclose(
        shuffled[EMPLOYER].to_numpy(), straight[EMPLOYER].to_numpy(), rtol=1e-11
    )


@_PROPERTY_SETTINGS
@given(_populations(), st.floats(1e-3, 1e3, allow_nan=False))
def test_weights_are_homogeneous_of_degree_minus_one(population, factor) -> None:
    rows, weights = population
    base = _run(rows, weights=weights)
    scaled = _run(rows, weights=[weight * factor for weight in weights])
    np.testing.assert_allclose(
        _values(scaled, EMPLOYER) * factor, _values(base, EMPLOYER), rtol=1e-10
    )
    assert _column_total(scaled) == pytest.approx(_column_total(base), rel=1e-10)
    assert us_esi_premiums_summary(scaled)[
        "anchor_universe_employer_total"
    ] == pytest.approx(ANCHOR, rel=1e-11)


@_PROPERTY_SETTINGS
@given(_populations(), st.integers(0, 2**31 - 1))
def test_staging_is_deterministic_restageable_and_clone_safe(population, seed) -> None:
    rows, weights = population
    once = _run(rows, weights=weights, seed=seed)
    # The assignment draws nothing, so another seed changes no one.
    again = _run(rows, weights=weights, seed=seed + 1)
    # Staging a staged frame again from its raw columns changes no one: the
    # stage reads only the raw ASEC columns, never its own outputs.
    stripped = _reweighted(once, once.weights_for("household").values)
    stripped = stripped.replace_tables(
        person=stripped.table("person").drop(
            columns=list(US_ESI_PREMIUMS_OUTPUT_COLUMNS)
        )
    )
    restaged = with_us_esi_premium_inputs(stripped, seed=seed, time_period=TIME_PERIOD)
    for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS:
        assert _values(again, column).tolist() == _values(once, column).tolist()
        assert _values(restaged, column).tolist() == _values(once, column).tolist()
    cloned = _cloned(once)
    assert us_esi_premiums_summary(cloned)["clone_disagreement_source_persons"] == 0
    for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS:
        assert _weights(cloned) @ _values(cloned, column) == pytest.approx(
            _weights(once) @ _values(once, column), rel=1e-11, abs=1e-6
        )
    assert us_esi_premiums_summary(cloned)[
        "anchor_universe_employer_total"
    ] == pytest.approx(ANCHOR, rel=1e-11)


@_PROPERTY_SETTINGS
@given(_populations())
def test_pricing_other_policyholders_never_raises_a_workers_premium(population) -> None:
    rows, weights = population
    priced = _run(rows, weights=weights)
    person = priced.table("person")
    universe = (
        person["NOW_OWNGRP"].eq(1)
        & person["PEMLR"].isin([1, 2])
        & person["PEIO1COW"].isin([1, 2, 3, 4, 5, 6])
    ).to_numpy()
    # The same frame with every policyholder outside the column uncovered:
    # nothing is left to price but the column, so it carries the whole anchor.
    workers_only = _run(
        [
            row if keep else {**row, **_NO_COVERAGE}
            for row, keep in zip(rows, universe, strict=True)
        ],
        weights=weights,
    )
    assert _column_total(workers_only) == pytest.approx(ANCHOR, rel=1e-11)
    assert (
        _values(priced, EMPLOYER) <= _values(workers_only, EMPLOYER) * (1 + 1e-11)
    ).all()
    assert _column_total(priced) <= ANCHOR * (1 + 1e-11)


@_PROPERTY_SETTINGS
@given(
    st.sampled_from([1, 2, 3]),
    st.sampled_from([1, 2, 3, 4, 5, 6]),
    st.sampled_from([4, 5, 6]),
    st.sampled_from(_STATES),
    st.floats(0.5, 500.0, allow_nan=False),
)
def test_the_published_mix_reconciles_sampled_private_cells_through_the_stage(
    tier_code, noemp, sector, state, mass
) -> None:
    tier = esi._TIER_BY_CODE[tier_code]
    share = _no_contribution(tier, esi._SIZE_BY_NOEMP[noemp])
    cell = {
        "NOW_GRPFTYP2": tier_code,
        "NOW_GRPFTYP": 1 if tier_code in (1, 2) else 2,
        "NOEMP": noemp,
        "PEIO1COW": sector,
        "state_fips": state,
    }
    result = _run(
        [{**cell, "NOW_HIPAID": 1}, {**cell, "NOW_HIPAID": 2}],
        weights=[mass * share, mass * (1 - share)],
    )
    summary = us_esi_premiums_summary(result)
    assert summary["raw_over_published_employer_mean"] == pytest.approx(1.0)


# --- the registers the stage moves -------------------------------------------------


class TestRegisters:
    def test_the_input_is_a_required_release_column_with_no_exclusion(self) -> None:
        required = us_release_input_coverage_required_columns()
        assert EMPLOYER in required
        assert EMPLOYER not in set(us_release_input_coverage_reviewed_exclusions())
        # Not produced, so not required: the pre-tax employee premium waits
        # for the engine's disjoint premium contract (policyengine-us#10046).
        assert "pre_tax_health_insurance_premiums" not in required

    def test_the_parity_gap_register_no_longer_exempts_the_employer_premium(
        self,
    ) -> None:
        payload = json.loads(
            files("microcosm.build.us")
            .joinpath("ecps_parity_known_gaps.json")
            .read_text()
        )
        assert EMPLOYER not in payload["known_gaps"]

    def test_a_shipped_reform_probe_binds_through_the_input(self) -> None:
        probes = {probe.id: probe for probe in us_release_reform_coverage_probes()}
        employer = probes["employer_sponsored_insurance_premium_neutralization"]
        assert employer.neutralized_variable == EMPLOYER
        assert employer.budget_measure == "cbo_household_market_income"
        assert employer.effect_direction == "baseline_minus_reform"
        assert employer.expected_sign == "positive"
        assert 0 < employer.min_abs_effect < ANCHOR
        assert "pre_tax_health_insurance_premium_neutralization" not in probes

    def test_the_anchor_family_is_compiled_and_the_cross_checks_are_not(
        self,
    ) -> None:
        manifest = json.loads(
            files("microcosm.build.us")
            .joinpath("target_parity_manifest.json")
            .read_text()
        )
        families = manifest["families"]
        anchor = families["bea_nipa.private_group_health_insurance"]
        assert anchor["status"] == "compiled"
        assert "scale anchor" in anchor["note"]
        assert "B4923C" in anchor["note"]
        assert "active and retired" in anchor["note"]
        assert "us_esi_premiums_anchor_gate" in anchor["note"]
        assert "us_esi_premiums_anchor_feed_mismatches" in anchor["note"]
        assert "microcosm#2345" in anchor["note"]
        nhe = families["cms_nhe.esi_employer_contribution_premiums"]
        assert nhe["classification"] == "deferred"
        assert "retirees" in nhe["reason"] and "d1317" in nhe["reason"]
        private = families["cms_nhe.esi_private_employer_contribution_premiums"]
        assert private["classification"] == "deferred"
        assert "no gate reads this fact" in private["fence"]["verdict_basis"]
        # Each cross-check states its own verdict basis.
        assert nhe["fence"]["verdict_basis"] != private["fence"]["verdict_basis"]

    @pytest.mark.parametrize(
        ("pool", "scale", "holders", "column", "mean", "share"),
        [
            # The default pool (docs/us-asec-source-pins.md) and the historical
            # Build J/N/P pool; figures quoted in the docs and the registers.
            ("2023_2025", 0.9708, 73.97e6, 863.85e9, 11_679, 0.8842),
            ("2022_2024", 0.9653, 74.06e6, 862.16e9, 11_642, 0.8824),
        ],
    )
    def test_the_receipts_reproduce_the_documented_measurements(
        self, pool, scale, holders, column, mean, share
    ) -> None:
        receipt = json.loads(
            (
                _REPOSITORY_ROOT
                / f"experiments/us-esi-454/receipts/stage_on_pool_{pool}.json"
            ).read_text()
        )
        summary = receipt["summary"]
        years = [int(year) for year in pool.split("_")]
        assert receipt["pooled_income_years"] == list(range(years[0], years[1] + 1))
        assert receipt["signal_gate"] == {"passed": True, "failures": []}
        assert receipt["anchor_gate"]["passed"] is True
        clone = receipt["puf_support_clone"]
        assert clone["signal_gate"]["passed"] and clone["anchor_gate"]["passed"]
        for totals in (summary, clone["anchor_gate"]):
            assert totals["anchor_universe_employer_total"] == pytest.approx(
                ANCHOR, rel=1e-12
            )
            assert totals["employer_premium_total"] == pytest.approx(column, rel=1e-4)
        assert summary["cells_sha256"] == esi._CELLS_SHA256
        assert summary["source_columns_missing"] == []
        assert summary["scale_factor"] == pytest.approx(scale, abs=5e-5)
        assert summary["employed_share_of_anchor_universe"] == pytest.approx(
            share, abs=5e-5
        )
        assert summary["employer_premium_positive_persons"] == pytest.approx(
            holders, rel=1e-3
        )
        assert summary["employer_premium_mean_per_positive_person"] == pytest.approx(
            mean, abs=1
        )
        details = receipt["anchor_gate"]["details"]
        assert details["cross_check_ratio"] == pytest.approx(ANCHOR / NHE)
        active = details["private_active_cross_check"]
        assert active["meps_ic_private_active_employer_total"] == pytest.approx(
            668.6e9, rel=5e-4
        )
        # The private part of the column against MEPS-IC's own active total.
        assert 0.99 < active["ratio"] < 1.0
        sensitivity = receipt["other_policyholder_sensitivity"]
        assert sensitivity["as_built_other_priced_as_active"][
            "employer_premium_total"
        ] == pytest.approx(summary["employer_premium_total"])
        assert sensitivity["other_not_priced_all_anchor_on_employed"][
            "employer_premium_total"
        ] == pytest.approx(ANCHOR)
        assert (
            summary["employer_premium_total"]
            < sensitivity["other_65_plus_priced_at_half"]["employer_premium_total"]
            < ANCHOR
        )
        restored = ["NOW_OWNGRP", "NOW_HIPAID", "NOW_GRPFTYP", "NOW_GRPFTYP2"]
        for source in receipt["pool_census_person_columns"]:
            assert source["columns_added"][-6:] == [*restored, "PEMLR", "NOEMP"]


# --- the cell-table extraction tool ---------------------------------------------------


def _load_cells_tool():
    path = _REPOSITORY_ROOT / "tools" / "build_us_meps_ic_esi_cells.py"
    spec = importlib.util.spec_from_file_location("build_us_meps_ic_esi_cells", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestCellsTool:
    def test_committed_cells_carry_the_tools_pins(self) -> None:
        tool = _load_cells_tool()
        assert {pin.key: pin.sha256 for pin in tool.PDFS} == {
            key: source["sha256"] for key, source in _CELLS["sources"].items()
        }
        assert tool.render(dict(_CELLS)) == tool.OUTPUT_PATH.read_text()

    def test_row_parser_reads_suppression_and_reliability_marks(self) -> None:
        tool = _load_cells_tool()
        block = [
            "Table II.D.2 Average total employee contribution: United States, 2025",
            "United States        7,314   6,113   7,721   9,242   7,310   7,050   7,760   7,246",
            "Alaska               6,993      --   5,811 * 8,001   7,406   6,750      --   7,184",
            "West Virginia        6,100   5,000   5,500   6,000   6,300   6,200   5,400   6,250",
            "Virginia             7,000   6,500   6,800   7,100   7,200   6,900   6,700   7,050",
        ]
        values, unreliable = tool._row_values(block, "Alaska", 8, "II.D.2")
        assert values == [6993, None, 5811, 8001, 7406, 6750, None, 7184]
        assert unreliable == [False, False, True, False, False, False, False, False]
        virginia, _ = tool._row_values(block, "Virginia", 8, "II.D.2")
        assert virginia[0] == 7000

    def test_a_flagged_or_suppressed_national_row_is_refused(self) -> None:
        tool = _load_cells_tool()
        pin = next(pin for pin in tool.PDFS if pin.key == "private_state_2025")
        head = "Table II.C.4.a Percent of enrollees: United States, 2025"
        good = "United States   13.0%  52.7%  32.6%  24.4%  13.4%  4.8%  35.5%  8.7%"
        row = tool._national_row([head, good], pin, "II.C.4.a")
        assert (row["total"], row["lt50"], row["50plus"]) == (13.0, 35.5, 8.7)
        # A flag on a column the stage does not read is tolerated.
        tolerated = good.replace("4.8%", "4.8% *")
        assert tool._national_row([head, tolerated], pin, "II.C.4.a")["lt50"] == 35.5
        for bad in (good.replace("35.5%", "35.5% *"), good.replace("8.7%", "--")):
            with pytest.raises(tool.ExtractionError, match="suppressed or flagged"):
                tool._national_row([head, bad], pin, "II.C.4.a")

    def test_row_parser_refuses_a_missing_duplicated_or_short_row(self) -> None:
        tool = _load_cells_tool()
        row = "Ohio      1   2   3"
        with pytest.raises(tool.ExtractionError, match="matched 0 rows"):
            tool._row_values([row], "Iowa", 3, "X")
        with pytest.raises(tool.ExtractionError, match="matched 2 rows"):
            tool._row_values([row, row], "Ohio", 3, "X")
        with pytest.raises(tool.ExtractionError, match="has 3 values, not 8"):
            tool._row_values([row], "Ohio", 8, "X")


def test_a_fragmented_person_table_takes_the_stage_without_a_fragmentation_warning():
    """A person table read from a checkpoint holds one block per column, and
    the stage adds its columns to a shallow copy of it; pandas' "highly
    fragmented" warning must not reach the build log."""

    fragmented = with_fragmented_table(
        _frame([{"NOW_HIPAID": 1}, {}, {"NOW_HIPAID": 1}]), "person"
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        result = with_us_esi_premium_inputs(fragmented, seed=0, time_period=TIME_PERIOD)

    assert fragmentation_warning_messages(recorded) == []
    assert EMPLOYER in result.table("person")

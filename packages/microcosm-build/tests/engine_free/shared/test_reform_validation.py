"""Reform-validation payload assembly, isolated from policyengine-us.

The simulation is injected, so these tests exercise the budget-effect math and
the in-sample/out-of-sample split without running a Microsimulation.
"""

from __future__ import annotations

import json

import pytest

import microcosm.build.us_runtime.reform_validation as reform_validation_module
from microcosm.build.us_runtime.reform_validation import (
    REFORM_VALIDATION_SCHEMA_VERSION,
    ReformValidationSpec,
    in_sample_reform_specs,
    out_of_sample_reform_specs,
    reform_validation_payload,
    tax_expenditure_reform_specs,
    write_reform_validation,
)


class _FakeSeries:
    def __init__(self, total: float) -> None:
        self._total = total

    def sum(self) -> float:
        return self._total


class _FakeSim:
    """A sim whose weighted total for a measure shifts by a per-reform delta."""

    def __init__(self, totals: dict[str, float]) -> None:
        self._totals = totals

    def calculate(self, measure: str, period):  # noqa: ARG002
        return _FakeSeries(self._totals[measure])


def _oos_spec(score: float, *, category: str = "Other") -> ReformValidationSpec:
    return ReformValidationSpec(
        id="obbba_salt",
        name="OBBBA — SALT cap to $40k",
        category=category,
        in_sample=False,
        period=2024,
        jct_score=score,
        jct_window="FY2025-2034",
        jct_source="JCX-00-25",
        jct_source_url="https://www.jct.gov/",
        parameter_changes={"gov.example.cap": {"2025-01-01.2034-12-31": 40000}},
    )


def test_spec_requires_exactly_one_reform_definition():
    with pytest.raises(ValueError):
        ReformValidationSpec(
            id="x",
            name="x",
            category="c",
            in_sample=False,
            period=2024,
            jct_score=1.0,
            jct_window="",
            jct_source="",
            jct_source_url="",
        )
    with pytest.raises(ValueError):
        ReformValidationSpec(
            id="x",
            name="x",
            category="c",
            in_sample=False,
            period=2024,
            jct_score=1.0,
            jct_window="",
            jct_source="",
            jct_source_url="",
            neutralized_variable="v",
            parameter_changes={"a": 1},
        )


def test_in_sample_uses_calibration_estimate_no_simulation():
    specs = (
        ReformValidationSpec(
            id="nation/jct/mortgage",
            name="Mortgage interest deduction",
            category="JCT tax expenditure",
            in_sample=True,
            period=2024,
            jct_score=30e9,
            jct_window="annual",
            jct_source="JCT",
            jct_source_url="",
            neutralized_variable="mortgage_interest_deduction",
        ),
    )

    def simulate(_reform):  # pragma: no cover - must not be called
        raise AssertionError("in-sample rows must not simulate")

    payload = reform_validation_payload(
        specs,
        period=2024,
        simulate=simulate,
        in_sample_estimates={"nation/jct/mortgage": 28e9},
    )
    row = payload["reforms"][0]
    assert row["in_sample"] is True
    assert row["microcosm"]["budget_effect"] == pytest.approx(28e9)
    assert row["jct"]["score"] == pytest.approx(30e9)


def test_out_of_sample_budget_effect_is_reform_minus_baseline(monkeypatch):
    # baseline income_tax total 2.0e12; under the reform it rises by 50e9.
    spec = _oos_spec(score=-60e9)
    monkeypatch.setattr(spec.__class__, "build_reform", lambda self: "REFORM")

    def simulate(reform):
        total = 2.0e12 + 50e9 if reform == "REFORM" else 2.0e12
        return _FakeSim({"income_tax": total})

    payload = reform_validation_payload([spec], period=2024, simulate=simulate)
    row = payload["reforms"][0]
    assert row["in_sample"] is False
    assert row["microcosm"]["budget_effect"] == pytest.approx(50e9)
    assert row["microcosm"]["baseline_total"] == pytest.approx(2.0e12)
    assert row["microcosm"]["reform_total"] == pytest.approx(2.05e12)
    assert row["jct"]["score"] == pytest.approx(-60e9)


def test_counterfactual_revert_flips_sign(monkeypatch):
    # With a single OBBBA row, the pre-OBBBA scoring baseline is the row's
    # revert patch and the component-on reform is the no-reform baseline.
    spec = _oos_spec(score=-33e9, category="OBBBA")
    object.__setattr__(spec, "effect_direction", "baseline_minus_reform")
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        lambda changes: frozenset(changes),
    )

    def simulate(reform):
        total = 2.033e12 if reform else 2.0e12
        return _FakeSim({"income_tax": total})

    payload = reform_validation_payload([spec], period=2024, simulate=simulate)
    assert payload["reforms"][0]["microcosm"]["budget_effect"] == pytest.approx(-33e9)


def test_obbba_components_score_stacked_in_jcx_order(monkeypatch):
    specs = (
        ReformValidationSpec(
            id="obbba_a",
            name="OBBBA A",
            category="OBBBA",
            in_sample=False,
            period=2026,
            jct_score=-100.0,
            jct_window="FY2026",
            jct_source="JCX",
            jct_source_url="",
            parameter_changes={
                "gov.example.a": {"2026-01-01.2026-12-31": 0},
            },
            effect_direction="baseline_minus_reform",
        ),
        ReformValidationSpec(
            id="obbba_b",
            name="OBBBA B",
            category="OBBBA",
            in_sample=False,
            period=2026,
            jct_score=60.0,
            jct_window="FY2026",
            jct_source="JCX",
            jct_source_url="",
            parameter_changes={
                "gov.example.b": {"2026-01-01.2026-12-31": 0},
            },
            effect_direction="baseline_minus_reform",
        ),
    )
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        lambda changes: frozenset(changes),
    )

    def simulate(reform):
        # Reform keys are the provisions still repealed. Pre-OBBBA repeals both;
        # the provisions are then enacted one at a time in order: A (only B still
        # repealed), then B (nothing repealed → reform is None).
        totals = {
            frozenset({"gov.example.a", "gov.example.b"}): 1_000.0,  # pre-OBBBA
            frozenset({"gov.example.b"}): 900.0,  # A enacted
            None: 960.0,  # A and B enacted
        }
        return _FakeSim({"income_tax": totals[reform]})

    payload = reform_validation_payload(specs, period=2026, simulate=simulate)
    rows = {row["id"]: row for row in payload["reforms"]}
    # A is scored against pre-OBBBA; B is scored against the post-A state, not
    # against pre-OBBBA — that stacking is the whole point.
    assert rows["obbba_a"]["microcosm"]["baseline_total"] == pytest.approx(1_000.0)
    assert rows["obbba_a"]["microcosm"]["reform_total"] == pytest.approx(900.0)
    assert rows["obbba_a"]["microcosm"]["budget_effect"] == pytest.approx(-100.0)
    assert rows["obbba_b"]["microcosm"]["baseline_total"] == pytest.approx(900.0)
    assert rows["obbba_b"]["microcosm"]["reform_total"] == pytest.approx(960.0)
    assert rows["obbba_b"]["microcosm"]["budget_effect"] == pytest.approx(60.0)
    # Stacked line effects telescope to the true total OBBBA effect.
    total = sum(rows[i]["microcosm"]["budget_effect"] for i in ("obbba_a", "obbba_b"))
    assert total == pytest.approx(960.0 - 1_000.0)


def test_obbba_mixed_measures_stack_per_group(monkeypatch):
    # The estate exemption is scored on estate_tax (not a component of
    # income_tax). A mixed-measure set must NOT degrade the income-tax
    # provisions to isolated scoring: they keep stacking as one group while the
    # estate provision scores within its own single-member group, with the
    # other group's reverts still applied.
    def spec(id_, path, measure):
        return ReformValidationSpec(
            id=id_,
            name=id_,
            category="OBBBA",
            in_sample=False,
            period=2026,
            jct_score=-1.0,
            jct_window="FY2026",
            jct_source="JCX",
            jct_source_url="",
            parameter_changes={path: {"2026-01-01.2026-12-31": 0}},
            effect_direction="baseline_minus_reform",
            budget_measure=measure,
        )

    specs = (
        spec("obbba_a", "gov.example.a", "income_tax"),
        spec("obbba_b", "gov.example.b", "income_tax"),
        spec("obbba_estate", "gov.example.estate", "estate_tax"),
    )
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        lambda changes: frozenset(changes),
    )

    def simulate(reform):
        # Keys are the provisions still repealed. Income group: A enacted
        # ({b, estate} repealed) then B enacted ({estate} repealed). Estate
        # group: estate enacted ({a, b} repealed). An isolated-fallback state
        # like {a, estate} is not in the table and would KeyError.
        totals = {
            frozenset({"gov.example.a", "gov.example.b", "gov.example.estate"}): {
                "income_tax": 1_000.0,
                "estate_tax": 50.0,
            },
            frozenset({"gov.example.b", "gov.example.estate"}): {
                "income_tax": 900.0,
                "estate_tax": 50.0,
            },
            frozenset({"gov.example.estate"}): {
                "income_tax": 960.0,
                "estate_tax": 50.0,
            },
            frozenset({"gov.example.a", "gov.example.b"}): {
                "income_tax": 1_000.0,
                "estate_tax": 30.0,
            },
        }
        return _FakeSim(totals[reform])

    payload = reform_validation_payload(specs, period=2026, simulate=simulate)
    rows = {row["id"]: row for row in payload["reforms"]}
    # Income-tax provisions still stack: B scores against the post-A state.
    assert rows["obbba_a"]["microcosm"]["budget_effect"] == pytest.approx(-100.0)
    assert rows["obbba_b"]["microcosm"]["baseline_total"] == pytest.approx(900.0)
    assert rows["obbba_b"]["microcosm"]["budget_effect"] == pytest.approx(60.0)
    # The estate provision scores on its own measure.
    assert rows["obbba_estate"]["microcosm"]["baseline_total"] == pytest.approx(50.0)
    assert rows["obbba_estate"]["microcosm"]["reform_total"] == pytest.approx(30.0)
    assert rows["obbba_estate"]["microcosm"]["budget_effect"] == pytest.approx(-20.0)


def test_obbba_pre_baseline_state_is_one_simulation_for_every_group(monkeypatch):
    # Every group stacks from the same pre-OBBBA state, so that state is
    # simulated once. A simulation offering ``prefetch`` (the release tool's
    # batched reform) gets every group's (measure, period) in one call before
    # any total is read, so the release scores the state in one pass.
    def spec(id_, path, measure):
        return ReformValidationSpec(
            id=id_,
            name=id_,
            category="OBBBA",
            in_sample=False,
            period=2026,
            jct_score=-1.0,
            jct_window="FY2026",
            jct_source="JCX",
            jct_source_url="",
            parameter_changes={path: {"2026-01-01.2026-12-31": 0}},
            effect_direction="baseline_minus_reform",
            budget_measure=measure,
        )

    specs = (
        spec("obbba_a", "gov.example.a", "income_tax"),
        spec("obbba_b", "gov.example.b", "income_tax"),
        spec("obbba_estate", "gov.example.estate", "estate_tax"),
    )
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        lambda changes: frozenset(changes),
    )
    pre_obbba = frozenset({"gov.example.a", "gov.example.b", "gov.example.estate"})
    totals = {
        pre_obbba: {"income_tax": 1_000.0, "estate_tax": 50.0},
        frozenset({"gov.example.b", "gov.example.estate"}): {"income_tax": 900.0},
        frozenset({"gov.example.estate"}): {"income_tax": 960.0},
        frozenset({"gov.example.a", "gov.example.b"}): {"estate_tax": 30.0},
    }
    simulated = []
    prefetched = []

    class _PrefetchingSim(_FakeSim):
        def __init__(self, reform) -> None:
            super().__init__(totals[reform])
            self._reform = reform
            self._read = []

        def prefetch(self, requests):
            assert not self._read
            prefetched.append((self._reform, tuple(requests)))

        def calculate(self, measure, period):
            self._read.append(measure)
            return super().calculate(measure, period)

    def simulate(reform):
        simulated.append(reform)
        return _PrefetchingSim(reform)

    payload = reform_validation_payload(specs, period=2026, simulate=simulate)
    assert simulated.count(pre_obbba) == 1
    assert [requests for reform, requests in prefetched if reform == pre_obbba] == [
        (("income_tax", 2026), ("estate_tax", 2026))
    ]
    rows = {row["id"]: row for row in payload["reforms"]}
    assert rows["obbba_a"]["microcosm"]["baseline_total"] == pytest.approx(1_000.0)
    assert rows["obbba_b"]["microcosm"]["budget_effect"] == pytest.approx(60.0)
    assert rows["obbba_estate"]["microcosm"]["baseline_total"] == pytest.approx(50.0)
    assert rows["obbba_estate"]["microcosm"]["budget_effect"] == pytest.approx(-20.0)


def test_obbba_pre_baseline_state_reads_its_groups_in_ascending_period(monkeypatch):
    # One simulation answers every group's starting total. A later group
    # listed first is still read after the earlier one, since policyengine-us
    # 2.2.1 can fail to compute an earlier period after a later one.
    def spec(id_, path, period):
        return ReformValidationSpec(
            id=id_,
            name=id_,
            category="OBBBA",
            in_sample=False,
            period=period,
            jct_score=-1.0,
            jct_window="FY2026",
            jct_source="JCX",
            jct_source_url="",
            parameter_changes={path: {"2026-01-01.2027-12-31": 0}},
            effect_direction="baseline_minus_reform",
        )

    specs = (
        spec("obbba_late", "gov.example.late", 2027),
        spec("obbba_early", "gov.example.early", 2026),
    )
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        lambda changes: frozenset(changes),
    )
    pre_obbba = frozenset({"gov.example.late", "gov.example.early"})
    read_periods = {}

    class _PeriodRecordingSim:
        def __init__(self, reform) -> None:
            self._reform = reform

        def calculate(self, measure, period):
            read_periods.setdefault(self._reform, []).append(period)
            return _FakeSeries(1_000.0 if self._reform == pre_obbba else 900.0)

    reform_validation_payload(specs, period=2026, simulate=_PeriodRecordingSim)
    assert read_periods[pre_obbba] == [2026, 2027]


def test_obbba_stacked_scoring_releases_intermediate_simulations(monkeypatch):
    specs = tuple(
        ReformValidationSpec(
            id=f"obbba_{name}",
            name=f"OBBBA {name}",
            category="OBBBA",
            in_sample=False,
            period=2026,
            jct_score=None,
            jct_window="FY2026",
            jct_source="JCX",
            jct_source_url="",
            parameter_changes={
                f"gov.example.{name}": {"2026-01-01.2026-12-31": 0},
            },
            effect_direction="baseline_minus_reform",
        )
        for name in ("a", "b", "c")
    )
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        lambda changes: frozenset(changes),
    )

    live_simulations = 0

    class _TrackedSim(_FakeSim):
        def __init__(self, total: float) -> None:
            nonlocal live_simulations
            assert live_simulations == 0
            live_simulations += 1
            super().__init__({"income_tax": total})

        def __del__(self) -> None:
            nonlocal live_simulations
            live_simulations -= 1

    def simulate(reform):
        totals = {
            frozenset({"gov.example.a", "gov.example.b", "gov.example.c"}): 1000.0,
            frozenset({"gov.example.b", "gov.example.c"}): 900.0,
            frozenset({"gov.example.c"}): 960.0,
            None: 970.0,
        }
        return _TrackedSim(totals[reform])

    payload = reform_validation_payload(specs, period=2026, simulate=simulate)
    assert [row["id"] for row in payload["reforms"]] == [
        "obbba_a",
        "obbba_b",
        "obbba_c",
    ]
    assert live_simulations == 0


def test_shipped_obbba_config_is_out_of_sample_counterfactual():
    specs = out_of_sample_reform_specs(period=2026)
    assert {s.id for s in specs} >= {"obbba_no_tax_on_tips", "obbba_no_tax_on_overtime"}
    assert any(s.jct_score and s.jct_score < 0 for s in specs)
    assert any(s.jct_score and s.jct_score > 0 for s in specs)
    # Every shipped OBBBA row carries a JCX-35-25 benchmark: the senior
    # deduction (formerly the one unbenchmarked row) is folded into the
    # personal-exemption row, matching the combined scope of Ch.1 line 3.
    assert all(s.jct_score is not None for s in specs)
    for spec in specs:
        assert spec.effect_direction == "baseline_minus_reform"
        assert spec.period == 2026
        assert spec.jct_source.startswith("JCX-35-25")


def test_shipped_obbba_line3_scores_combined_sec_70103_scope():
    # JCX-35-25 Ch.1 line 3 nets the temporary senior deduction against the
    # exemption termination (OBBBA Sec. 70103). The counterfactual patch must
    # revert BOTH, or the modeled scope is narrower than the benchmark scope.
    spec = next(
        s
        for s in out_of_sample_reform_specs(period=2026)
        if s.id == "obbba_personal_exemption_termination"
    )
    paths = set(spec.parameter_changes or {})
    assert paths == {
        "gov.irs.income.exemption.suspended",
        "gov.irs.deductions.senior_deduction.amount",
    }, paths


def test_shipped_obbba_parameter_patches_are_pairwise_disjoint():
    # stacked_obbba_effects tracks enactment by parameter path: a path shared
    # by two provisions would silently corrupt both the merged pre-OBBBA
    # baseline and the incremental scoring, so disjointness is load-bearing.
    specs = out_of_sample_reform_specs(period=2026)
    seen: dict[str, str] = {}
    for spec in specs:
        for path in spec.parameter_changes or {}:
            assert path not in seen, (
                f"{path} appears in both {seen[path]} and {spec.id}"
            )
            seen[path] = spec.id


def test_shipped_obbba_specs_are_in_jcx_line_order():
    # The stack enacts provisions in file order; JCT scores each line given
    # the lines above it, so file order must follow the JCX-35-25 document
    # order for the increments to be comparable.
    import re

    specs = out_of_sample_reform_specs(period=2026)
    keys = []
    for spec in specs:
        if spec.budget_measure != "income_tax":
            continue  # other measures stack in their own group
        m = re.search(r"Ch\.(\d+)(?:\.([A-C]))? line (\d+)", spec.jct_source or "")
        assert m, f"{spec.id}: cannot parse JCX position from {spec.jct_source!r}"
        keys.append((int(m.group(1)), m.group(2) or "", int(m.group(3))))
    assert keys == sorted(keys), keys


def test_itemized_benefit_limit_counterfactual_keeps_pease():
    # OBBBA line 11 = OBBBA itemized-deduction cap vs present-law Pease. The
    # counterfactual must revert ONLY the OBBBA cap (obbb.applies); disabling
    # the whole limitation (limitation.applies=False) drops present-law Pease,
    # which flips the sign (measures cap-vs-nothing, +, instead of cap-vs-Pease,
    # the JCT-scored cost).
    spec = next(
        s
        for s in out_of_sample_reform_specs(period=2026)
        if s.id == "obbba_itemized_tax_benefit_limit"
    )
    paths = set(spec.parameter_changes or {})
    assert paths == {"gov.irs.deductions.itemized.limitation.obbb.applies"}, paths
    assert "gov.irs.deductions.itemized.limitation.applies" not in paths, (
        "must not disable the whole limitation (drops present-law Pease)"
    )


def test_shipped_tax_expenditure_specs_neutralize_big_provisions():
    specs = tax_expenditure_reform_specs(period=2024)
    by_id = {s.id for s in specs}
    assert {
        "te_ctc",
        "te_eitc",
        "te_cdcc",
        "te_standard_deduction",
        "te_itemized_total",
    } <= by_id
    for spec in specs:
        assert spec.neutralized_variable  # all are repeals
        assert spec.effect_direction == "reform_minus_baseline"  # neutralize raises tax
    eitc = next(s for s in specs if s.id == "te_eitc")
    assert eitc.in_sample is True  # calibrated to SOI EITC targets
    std = next(s for s in specs if s.id == "te_standard_deduction")
    assert std.jct_score is None  # baseline in both JCT and Treasury — no benchmark


def test_out_of_sample_specs_carry_fy2027_and_emit_it():
    specs = out_of_sample_reform_specs(period=2026)
    rates = next(s for s in specs if s.id == "obbba_reduced_rates")
    # FY2027 (first full fiscal year) is larger than the FY2026 ramp figure.
    assert rates.jct_score_fy2027 == -222154000000
    assert abs(rates.jct_score_fy2027) > abs(rates.jct_score)
    payload = reform_validation_payload([rates], period=2026, simulate=None)
    assert payload["reforms"][0]["jct"]["score_fy2027"] == -222154000000


def test_null_benchmark_row_publishes_magnitude_only(monkeypatch):
    spec = ReformValidationSpec(
        id="te_std",
        name="Standard deduction",
        category="Tax expenditure",
        in_sample=False,
        period=2024,
        jct_score=None,
        jct_window="FY2024",
        jct_source="not scored",
        jct_source_url="",
        neutralized_variable="standard_deduction",
    )
    monkeypatch.setattr(spec.__class__, "build_reform", lambda self: "REFORM")

    def simulate(reform):
        return _FakeSim({"income_tax": 2.28e12 if reform is not None else 2.0e12})

    payload = reform_validation_payload([spec], period=2024, simulate=simulate)
    row = payload["reforms"][0]
    assert row["jct"]["score"] is None
    assert row["microcosm"]["budget_effect"] == pytest.approx(280e9)  # repeal magnitude


def test_out_of_sample_null_when_no_simulate():
    payload = reform_validation_payload([_oos_spec(-1.0)], period=2024, simulate=None)
    assert payload["reforms"][0]["microcosm"]["budget_effect"] is None
    assert payload["schema_version"] == REFORM_VALIDATION_SCHEMA_VERSION
    # A release built with out-of-sample reforms but no simulation must mark
    # itself, so a null budget effect is never mistaken for a genuine result.
    assert payload["out_of_sample_simulated"] is False


def test_out_of_sample_simulated_flag_true_when_simulated(monkeypatch):
    spec = _oos_spec(-1.0)
    monkeypatch.setattr(spec.__class__, "build_reform", lambda self: "REFORM")

    def simulate(reform):
        return _FakeSim({"income_tax": 2.0e12 if reform is None else 1.99e12})

    payload = reform_validation_payload([spec], period=2024, simulate=simulate)
    assert payload["out_of_sample_simulated"] is True


def test_out_of_sample_simulated_flag_true_when_only_in_sample():
    # No out-of-sample specs => the fidelity test is vacuously complete.
    spec = in_sample_reform_specs(period=2024)[0]
    payload = reform_validation_payload(
        [spec], period=2024, in_sample_estimates={spec.id: 1.0}
    )
    assert payload["out_of_sample_simulated"] is True


def test_in_sample_specs_built_from_jct_reforms():
    specs = in_sample_reform_specs(period=2024)
    assert specs, "expected at least one JCT tax-expenditure reform"
    assert all(s.in_sample for s in specs)
    assert all(s.neutralized_variable for s in specs)


def test_out_of_sample_specs_load_from_default_config():
    # The shipped OBBBA config (if present) must parse into valid specs.
    specs = out_of_sample_reform_specs(period=2024)
    for spec in specs:
        assert spec.in_sample is False
        assert spec.parameter_changes
        assert spec.jct_source


def test_write_round_trips(tmp_path):
    payload = reform_validation_payload([_oos_spec(-1.0)], period=2024, simulate=None)
    path = write_reform_validation(payload, tmp_path / "reform_validation.json")
    assert json.loads(path.read_text())["reforms"][0]["id"] == "obbba_salt"


def test_soi_baseline_levels_load_from_default_config():
    from microcosm.build.us_runtime.reform_validation import soi_baseline_level_specs

    levels = soi_baseline_level_specs()
    assert len(levels) >= 8
    ids = [lv.id for lv in levels]
    assert len(ids) == len(set(ids))
    for lv in levels:
        assert lv.benchmark_value > 0
        assert lv.benchmark_year.startswith("TY")
        assert "SOI" in lv.source
        assert lv.source_url
        # A level never tests an income line, the EITC or itemized components,
        # which the build has always calibrated.
        assert lv.variable not in {
            "adjusted_gross_income",
            "eitc",
            "taxable_income",
            "itemized_taxable_income_deductions",
        }
    income_tax = next(lv for lv in levels if lv.id == "soi_income_tax_net")
    assert income_tax.benchmark_value == pytest.approx(2_042_047_899_000)


def test_soi_levels_the_build_aims_at_are_in_sample():
    from microcosm.build.us_runtime.fiscal_targets import SOI_AMOUNT_MEASURE_VARIABLES
    from microcosm.build.us_runtime.reform_validation import soi_baseline_level_specs

    levels = soi_baseline_level_specs()
    marked = {lv.id for lv in levels if lv.in_sample}
    assert marked == {
        "soi_ctc_nonrefundable",
        "soi_ctc_refundable",
        "soi_education_credits",
    }
    # The nonrefundable child credit is calibrated as ``ctc`` capped at the tax.
    aimed_at = set(SOI_AMOUNT_MEASURE_VARIABLES.values())
    assert {lv.id for lv in levels if lv.variable in aimed_at} <= marked


@pytest.mark.parametrize("simulated", [True, False])
def test_an_in_sample_level_is_published_as_in_sample(simulated):
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    level = BaselineLevelSpec(
        id="soi_ctc_refundable",
        name="ACTC",
        variable="refundable_ctc",
        period=2024,
        benchmark_value=3.45e10,
        benchmark_year="TY2023",
        source="IRS SOI",
        source_url="https://example.test",
        in_sample=True,
    )
    payload = reform_validation_payload(
        (),
        period=2024,
        simulate=(lambda reform: _FakeSim({"refundable_ctc": 3.5e10}))
        if simulated
        else None,
        baseline_levels=(level,),
    )
    assert payload["reforms"][0]["in_sample"] is True
    # Nothing out of sample was skipped, so the payload isn't marked partial.
    assert payload["out_of_sample_simulated"] is True


def test_baseline_levels_share_one_simulation_and_emit_rows():
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    calls = []

    def simulate(reform):
        calls.append(reform)
        return _FakeSim({"cdcc": 3.6e9, "savers_credit": 2.2e9})

    levels = (
        BaselineLevelSpec(
            id="soi_cdcc",
            name="CDCC",
            variable="cdcc",
            period=2024,
            benchmark_value=3.47e9,
            benchmark_year="TY2023",
            source="IRS SOI Pub 1304 TY2023, Table 3.3",
            source_url="https://www.irs.gov/pub/irs-soi/23in33ar.xls",
        ),
        BaselineLevelSpec(
            id="soi_savers",
            name="Saver's credit",
            variable="savers_credit",
            period=2024,
            benchmark_value=2.04e9,
            benchmark_year="TY2023",
            source="IRS SOI Pub 1304 TY2023, Table 3.3",
            source_url="https://www.irs.gov/pub/irs-soi/23in33ar.xls",
        ),
    )
    payload = reform_validation_payload(
        (), period=2024, simulate=simulate, baseline_levels=levels
    )
    # Both levels read the one shared baseline simulation.
    assert calls == [None]
    rows = {row["id"]: row for row in payload["reforms"]}
    cdcc = rows["soi_cdcc"]
    assert cdcc["category"] == "IRS SOI actual"
    assert cdcc["in_sample"] is False
    assert cdcc["jct"]["score"] == pytest.approx(3.47e9)
    assert cdcc["jct"]["score_type"] == "actual"
    assert cdcc["jct"]["window"] == "TY2023"
    assert cdcc["microcosm"]["budget_effect"] == pytest.approx(3.6e9)
    assert rows["soi_savers"]["microcosm"]["budget_effect"] == pytest.approx(2.2e9)
    assert payload["out_of_sample_simulated"] is True


def test_baseline_levels_null_without_simulate():
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    level = BaselineLevelSpec(
        id="soi_cdcc",
        name="CDCC",
        variable="cdcc",
        period=2024,
        benchmark_value=3.47e9,
        benchmark_year="TY2023",
        source="IRS SOI",
        source_url="https://example.test",
    )
    payload = reform_validation_payload(
        (), period=2024, simulate=None, baseline_levels=(level,)
    )
    assert payload["reforms"][0]["microcosm"]["budget_effect"] is None
    assert payload["reforms"][0]["scored_only"] is False
    # An unsimulated backtest must mark itself, same as skipped OBBBA rows.
    assert payload["out_of_sample_simulated"] is False


def test_capped_baseline_level_limits_credit_to_liability():
    import numpy as np

    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    class _WeightedSeries:
        def __init__(self, values, weights):
            self._values = np.asarray(values, dtype=float)
            self.weights = np.asarray(weights, dtype=float)

        def __array__(self, dtype=None):
            return self._values if dtype is None else self._values.astype(dtype)

        def sum(self):
            return float((self._values * self.weights).sum())

    class _ArraySim:
        # Two tax units (weights 10 and 1): the first has a $2,000 credit but
        # only $500 of pre-credit liability, so only $500 is usable.
        data = {
            "cdcc": ([2_000.0, 1_000.0], [10.0, 1.0]),
            "income_tax_before_credits": ([500.0, 5_000.0], [10.0, 1.0]),
        }

        def calculate(self, measure, period):
            values, weights = self.data[measure]
            return _WeightedSeries(values, weights)

    def simulate(reform):
        assert reform is None
        return _ArraySim()

    level = BaselineLevelSpec(
        id="soi_cdcc",
        name="CDCC",
        variable="cdcc",
        period=2024,
        benchmark_value=3.47e9,
        benchmark_year="TY2023",
        source="IRS SOI",
        source_url="https://example.test",
        cap_variable="income_tax_before_credits",
    )
    payload = reform_validation_payload(
        (), period=2024, simulate=simulate, baseline_levels=(level,)
    )
    row = payload["reforms"][0]
    # min(2000, 500)*10 + min(1000, 5000)*1 — NOT the uncapped 2000*10 + 1000.
    assert row["microcosm"]["budget_effect"] == pytest.approx(500 * 10 + 1_000)


def test_shipped_soi_levels_cap_nonrefundable_credits():
    from microcosm.build.us_runtime.reform_validation import soi_baseline_level_specs

    levels = {lv.id: lv for lv in soi_baseline_level_specs()}
    for capped in (
        "soi_cdcc",
        "soi_education_credits",
        "soi_savers_credit",
        "soi_ctc_nonrefundable",
    ):
        assert levels[capped].cap_variable == "income_tax_before_credits"
    # Taxes and refundable credits are clean concepts — no cap.
    for uncapped in (
        "soi_income_tax_net",
        "soi_amt",
        "soi_niit",
        "soi_se_tax",
        "soi_ctc_refundable",
    ):
        assert levels[uncapped].cap_variable is None


def _write_json(path, payload):
    path.write_text(json.dumps(payload))
    return path


def test_state_program_level_specs_carry_category_and_score_type(tmp_path):
    from microcosm.build.us_runtime.reform_validation import (
        state_program_level_specs,
    )

    config = _write_json(
        tmp_path / "state_program_levels.json",
        {
            "levels": [
                {
                    "id": "mn_ctc_wfc_total",
                    "name": "Minnesota CTC + Working Family Credit",
                    "variable": "mn_child_and_working_families_credits",
                    "period": 2024,
                    "benchmark": {
                        "value": 5.64e8,
                        "year": "TY2024",
                        "source": "MN DOR",
                        "source_url": "https://www.revenue.state.mn.us/",
                    },
                },
                {
                    "id": "il_eitc_total",
                    "name": "Illinois EITC (approximation)",
                    "variable": "il_eitc",
                    "period": 2024,
                    "benchmark": {
                        "value": 4.2e8,
                        "year": "TY2022",
                        "source": "20% x IRS SOI federal EITC in IL",
                        "source_url": "https://www.irs.gov/",
                        "score_type": "approximation",
                    },
                },
            ]
        },
    )
    specs = state_program_level_specs(config)
    assert [s.id for s in specs] == ["mn_ctc_wfc_total", "il_eitc_total"]
    # Default category + score_type for official rows; approximation carries
    # through from the benchmark block.
    assert specs[0].category == "State program actual"
    assert specs[0].benchmark_score_type == "actual"
    assert specs[1].benchmark_score_type == "approximation"


def test_level_rows_emit_per_spec_category_and_score_type():
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    level = BaselineLevelSpec(
        id="mn_ctc_wfc_total",
        name="Minnesota CTC + WFC",
        variable="mn_child_and_working_families_credits",
        period=2024,
        benchmark_value=5.64e8,
        benchmark_year="TY2024",
        source="MN DOR",
        source_url="",
        category="State program actual",
        benchmark_score_type="approximation",
    )
    sim = _FakeSim({"mn_child_and_working_families_credits": 5.5e8})
    payload = reform_validation_payload(
        (),
        period=2024,
        simulate=lambda reform: sim,
        baseline_levels=(level,),
    )
    row = payload["reforms"][0]
    assert row["category"] == "State program actual"
    assert row["jct"]["score_type"] == "approximation"
    assert row["microcosm"]["budget_effect"] == pytest.approx(5.5e8)


def test_soi_level_rows_keep_historical_category():
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    level = BaselineLevelSpec(
        id="soi_amt",
        name="AMT",
        variable="alternative_minimum_tax",
        period=2024,
        benchmark_value=2.7e9,
        benchmark_year="TY2023",
        source="IRS SOI",
        source_url="",
    )
    sim = _FakeSim({"alternative_minimum_tax": 2.8e9})
    payload = reform_validation_payload(
        (), period=2024, simulate=lambda reform: sim, baseline_levels=(level,)
    )
    row = payload["reforms"][0]
    assert row["category"] == "IRS SOI actual"
    assert row["jct"]["score_type"] == "actual"


def test_state_program_reform_specs_load(tmp_path):
    from microcosm.build.us_runtime.reform_validation import (
        state_program_reform_specs,
    )

    config = _write_json(
        tmp_path / "state_program_reforms.json",
        {
            "reforms": [
                {
                    "id": "state_mn_cwfc_repeal",
                    "name": "Repeal Minnesota CTC + Working Family Credit",
                    "neutralized_variable": "mn_child_and_working_families_credits",
                    "period": 2024,
                    "benchmark": {
                        "score": 8.3e8,
                        "window": "TY2024",
                        "source": "MN DOR (CTC $564M + WFC)",
                        "source_url": "https://www.revenue.state.mn.us/",
                    },
                }
            ]
        },
    )
    specs = state_program_reform_specs(config, period=2024)
    (spec,) = specs
    assert spec.category == "State program"
    assert spec.in_sample is False
    assert spec.budget_measure == "state_income_tax"
    assert spec.jct_score_type == "actual"
    assert spec.neutralized_variable == "mn_child_and_working_families_credits"
    assert spec.effect_direction == "reform_minus_baseline"


def test_state_reform_specs_load(tmp_path):
    from microcosm.build.us_runtime.reform_validation import state_reform_specs

    config = _write_json(
        tmp_path / "state_reforms.json",
        {
            "reforms": [
                {
                    "id": "state.mi.hb4170",
                    "name": "MI HB4170 flat rate cut",
                    "state": "MI",
                    "period": 2025,
                    "budget_measure": "mi_income_tax",
                    "parameter_changes": {
                        "gov.states.mi.tax.income.rate": {
                            "2025-01-01.2100-12-31": 0.0405
                        }
                    },
                    "benchmark": {
                        "score": -7.0e8,
                        "window": "annual",
                        "source": "Michigan HFA fiscal note",
                        "source_url": "https://www.legislature.mi.gov/",
                    },
                }
            ]
        },
    )
    specs = state_reform_specs(config, period=2026)
    (spec,) = specs
    assert spec.category == "State reform"
    assert spec.in_sample is False
    assert spec.period == 2025
    assert spec.budget_measure == "mi_income_tax"
    assert spec.jct_score == -7.0e8
    assert spec.jct_score_type == "fiscal_note"
    assert spec.parameter_changes
    assert spec.effect_direction == "reform_minus_baseline"


def test_state_reform_specs_shipped_config_loads():
    from microcosm.build.us_runtime.reform_validation import state_reform_specs

    specs = state_reform_specs(period=2026)
    # 8 original state bills (MA H5007 dropped: its DOR estimate has no
    # primary source) plus the tracker-informed expansion: state
    # credit/deduction bills and federal benchmark rows (ARPA provisions,
    # CBO rate option, UBI mechanical check).
    assert len(specs) >= 17
    assert all(not spec.in_sample for spec in specs)
    assert all(spec.parameter_changes for spec in specs)
    assert all(spec.jct_score is not None for spec in specs)
    by_category = {}
    for spec in specs:
        by_category.setdefault(spec.category, []).append(spec)
    assert set(by_category) == {"State reform", "Federal reform", "Mechanical check"}
    # State rows each score their own state's income tax.
    assert len(by_category["State reform"]) >= 13
    assert all(
        spec.budget_measure.endswith("_income_tax")
        for spec in by_category["State reform"]
    )
    # Federal rows score federal income tax against JCT/CBO published figures.
    assert all(
        spec.budget_measure == "income_tax" for spec in by_category["Federal reform"]
    )
    # Mechanical rows measure the reform's own spending variable, so the
    # benchmark is an exact external anchor (population x amount).
    assert all(
        spec.jct_score_type == "mechanical" for spec in by_category["Mechanical check"]
    )


def test_shipped_ks_hb2629_gives_a_surviving_spouse_the_head_of_household_amount():
    """HB2629 names no amount for a surviving spouse. Kansas has a qualifying
    surviving spouse file as head of household (K-40 instructions), so the
    reform sets that status to the bill's head-of-household amount."""
    from microcosm.build.us_runtime.reform_validation import state_reform_specs

    (spec,) = (
        spec for spec in state_reform_specs(period=2026) if spec.id == "state.ks.hb2629"
    )
    prefix = "gov.states.ks.tax.income.deductions.standard.base_amount."
    assert spec.parameter_changes == {
        f"{prefix}{status}": {"2026-01-01.2100-12-31": amount}
        for status, amount in {
            "SINGLE": 3_805,
            "SEPARATE": 4_320,
            "JOINT": 8_640,
            "HEAD_OF_HOUSEHOLD": 6_480,
            "SURVIVING_SPOUSE": 6_480,
        }.items()
    }


def test_default_baseline_level_specs_concatenates(monkeypatch, tmp_path):
    from microcosm.build.us_runtime import reform_validation as rv

    soi = _write_json(
        tmp_path / "soi.json",
        {
            "levels": [
                {
                    "id": "soi_x",
                    "name": "x",
                    "variable": "income_tax",
                    "period": 2024,
                    "benchmark": {"value": 1.0},
                }
            ]
        },
    )
    state = _write_json(
        tmp_path / "state.json",
        {
            "levels": [
                {
                    "id": "state_y",
                    "name": "y",
                    "variable": "mn_wfc",
                    "period": 2024,
                    "benchmark": {"value": 2.0},
                }
            ]
        },
    )
    fed = _write_json(
        tmp_path / "fed.json",
        {
            "levels": [
                {
                    "id": "fed_eitc_z",
                    "name": "z",
                    "variable": "eitc",
                    "state": "VA",
                    "period": 2024,
                    "benchmark": {"value": 3.0},
                }
            ]
        },
    )
    spm = _write_json(
        tmp_path / "spm.json",
        {
            "levels": [
                {
                    "id": "spm_w",
                    "name": "w",
                    "variable": "in_poverty",
                    "statistic": "rate",
                    "mask_variable": "is_child",
                    "state": "AL",
                    "period": 2024,
                    "benchmark": {"value": 0.146},
                }
            ]
        },
    )
    monkeypatch.setattr(rv, "_soi_baseline_levels_config_path", lambda: soi)
    monkeypatch.setattr(rv, "_state_program_levels_config_path", lambda: state)
    monkeypatch.setattr(rv, "_federal_eitc_by_state_config_path", lambda: fed)
    monkeypatch.setattr(rv, "_state_spm_poverty_levels_config_path", lambda: spm)
    specs = rv.default_baseline_level_specs()
    assert [s.id for s in specs] == ["soi_x", "state_y", "fed_eitc_z", "spm_w"]
    assert specs[0].category == "IRS SOI actual"
    assert specs[1].category == "State program actual"
    assert specs[2].category == "Federal EITC by state"
    assert specs[2].state == "VA"
    assert specs[3].category == "Census state SPM"
    assert specs[3].statistic == "rate"
    assert specs[3].mask_variable == "is_child"


def test_shipped_state_program_configs_are_well_formed():
    from microcosm.build.us_runtime.reform_validation import (
        state_program_level_specs,
        state_program_reform_specs,
    )

    levels = state_program_level_specs()
    reforms = state_program_reform_specs(period=2024)
    assert len(levels) >= 30
    assert len(reforms) >= 10
    ids = [s.id for s in levels] + [s.id for s in reforms]
    assert len(ids) == len(set(ids))
    for spec in levels:
        assert spec.benchmark_value > 0
        assert spec.variable
        assert spec.source and spec.source_url
        assert spec.category == "State program actual"
        assert spec.benchmark_score_type in {"actual", "approximation"}
        assert spec.period == 2024
    for spec in reforms:
        assert spec.jct_score and spec.jct_score > 0
        assert spec.neutralized_variable
        assert spec.budget_measure == "state_income_tax"
        assert spec.in_sample is False


def test_shipped_federal_eitc_by_state_levels_are_well_formed():
    from microcosm.build.us_runtime.reform_validation import (
        federal_eitc_state_level_specs,
    )

    specs = federal_eitc_state_level_specs()
    assert len(specs) == 18
    for spec in specs:
        assert spec.variable == "eitc"
        assert spec.state and len(spec.state) == 2
        assert spec.benchmark_value > 0
        assert spec.category == "Federal EITC by state"
        assert spec.benchmark_score_type == "actual"
        assert spec.period == 2024


def test_state_sliced_level_total_filters_households(monkeypatch):
    # A level with `state` must total the variable over that state's
    # households only, weighting by household weight.
    import numpy as np

    from microcosm.build.us_runtime.reform_validation import (
        BaselineLevelSpec,
        reform_validation_payload,
    )

    class _Series(np.ndarray):
        weights: np.ndarray

    def series(values, weights):
        arr = np.asarray(values, dtype=float).view(_Series)
        arr.weights = np.asarray(weights, dtype=float)
        return arr

    class _Sim:
        def calculate(self, variable, period, map_to=None):
            if variable == "eitc":
                assert map_to == "household"
                return series([100.0, 200.0, 300.0], [1.0, 2.0, 3.0])
            if variable == "state_code_str":
                return np.asarray(["VA", "OH", "VA"])
            raise AssertionError(variable)

    level = BaselineLevelSpec(
        id="fed_eitc_va",
        name="VA",
        variable="eitc",
        period=2024,
        benchmark_value=1_000.0,
        benchmark_year="TY2024",
        source="s",
        source_url="u",
        state="VA",
    )
    payload = reform_validation_payload(
        (), period=2024, baseline_levels=(level,), simulate=lambda reform: _Sim()
    )
    row = next(r for r in payload["reforms"] if r["id"] == "fed_eitc_va")
    # VA households: 100*1 + 300*3 = 1000
    assert row["microcosm"]["budget_effect"] == 1_000.0


def test_variable_list_level_sums_components(monkeypatch, tmp_path):
    # A list-valued `variable` totals each component and sums them (used for
    # unsplit official figures covering mutually exclusive elections).
    from microcosm.build.us_runtime import reform_validation as rv

    cfg = _write_json(
        tmp_path / "levels.json",
        {
            "levels": [
                {
                    "id": "combo",
                    "name": "combo",
                    "variable": ["a_var", "b_var"],
                    "period": 2024,
                    "benchmark": {"value": 5.0},
                }
            ]
        },
    )
    specs = rv.state_program_level_specs(cfg)
    assert specs[0].variable == ["a_var", "b_var"]

    class _Series(float):
        pass

    class _Sim:
        def calculate(self, variable, period, map_to=None):
            import numpy as np

            class _MS(np.ndarray):
                pass

            vals = {"a_var": 2.0, "b_var": 3.0}[variable]
            arr = np.asarray([vals]).view(_MS)
            return arr

    payload = rv.reform_validation_payload(
        (), period=2024, baseline_levels=specs, simulate=lambda reform: _Sim()
    )
    row = payload["reforms"][0]
    assert row["microcosm"]["budget_effect"] == 5.0


def test_md_eitc_repeal_neutralizes_tax_path_components():
    # md_eitc is a derived reporting total (md_refundable_eitc +
    # md_non_refundable_eitc) that Maryland's tax formula never reads;
    # neutralizing the umbrella is a proven no-op on md_income_tax. The
    # repeal must target both components on the tax path.
    from microcosm.build.us_runtime.reform_validation import (
        state_program_reform_specs,
    )

    spec = next(
        s
        for s in state_program_reform_specs(period=2024)
        if s.id == "state_repeal_md_eitc"
    )
    assert sorted(spec.neutralized_variable) == [
        "md_non_refundable_eitc",
        "md_refundable_eitc",
    ]


def test_neutralize_list_reform_targets_each_variable():
    # The list form of neutralized_variable must neutralize every listed
    # variable in one Reform (used where an umbrella total is off the tax
    # path and repeal needs its components). build_reform() lazily imports
    # policyengine_core, which the CI unit-test env intentionally lacks.
    pytest.importorskip("policyengine_core")
    from microcosm.build.us_runtime.reform_validation import (
        ReformValidationSpec,
    )

    spec = ReformValidationSpec(
        id="x",
        name="x",
        category="State program",
        in_sample=False,
        period=2024,
        jct_score=1.0,
        jct_window="",
        jct_source="",
        jct_source_url="",
        neutralized_variable=["a_var", "b_var"],
    )

    class _Recorder:
        def __init__(self):
            self.neutralized = []

        def neutralize_variable(self, name):
            self.neutralized.append(name)

    reform_cls = spec.build_reform()
    recorder = _Recorder()
    reform_cls.apply(recorder)
    assert recorder.neutralized == ["a_var", "b_var"]


class _FakeArraySeries:
    """Array-valued series with weights, mimicking a MicroSeries for np.asarray."""

    def __init__(self, values, weights) -> None:
        import numpy as np

        self._values = np.asarray(values)
        self.weights = np.asarray(weights)

    def __array__(self, dtype=None):
        return self._values if dtype is None else self._values.astype(dtype)

    def __len__(self) -> int:
        return len(self._values)


class _FakePersonSim:
    """Person-level fake for rate levels: named arrays plus person weights."""

    def __init__(self, arrays: dict, weights) -> None:
        self._arrays = arrays
        self._weights = weights

    def calculate(self, measure: str, period, map_to=None):  # noqa: ARG002
        return _FakeArraySeries(self._arrays[measure], self._weights)


def test_rate_level_computes_state_sliced_person_share():
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    # Four persons: two in AL (fips 1), two in CA (fips 6).
    sim = _FakePersonSim(
        {
            "in_poverty": [1, 0, 1, 1],
            "is_child": [1, 1, 0, 1],
            "state_fips": [1, 1, 6, 6],
        },
        weights=[10.0, 30.0, 20.0, 20.0],
    )

    def spec(id_, *, state=None, mask=None, value=0.5):
        return BaselineLevelSpec(
            id=id_,
            name=id_,
            variable="in_poverty",
            period=2024,
            benchmark_value=value,
            benchmark_year="2022-2024",
            source="Census",
            source_url="https://census.gov/",
            statistic="rate",
            state=state,
            mask_variable=mask,
        )

    payload = reform_validation_payload(
        [],
        period=2024,
        simulate=lambda reform: sim,
        baseline_levels=[
            spec("al_overall", state="AL"),
            spec("ca_overall", state="CA"),
            spec("us_child", mask="is_child"),
            spec("al_child", state="AL", mask="is_child"),
        ],
    )
    rows = {r["id"]: r for r in payload["reforms"]}
    # AL overall: poor weight 10 of 40 residents.
    assert rows["al_overall"]["microcosm"]["budget_effect"] == pytest.approx(0.25)
    # CA overall: both poor.
    assert rows["ca_overall"]["microcosm"]["budget_effect"] == pytest.approx(1.0)
    # National child: poor children 10 + 20 of child weight 10 + 30 + 20.
    assert rows["us_child"]["microcosm"]["budget_effect"] == pytest.approx(0.5)
    # AL child: poor child 10 of child weight 40.
    assert rows["al_child"]["microcosm"]["budget_effect"] == pytest.approx(0.25)
    for row in rows.values():
        assert row["unit"] == "percent"
        assert row["in_sample"] is False


def _nullable_rate_spec(id_, *, state=None, mask=None):
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    return BaselineLevelSpec(
        id=id_,
        name=id_,
        variable="in_poverty",
        period=2024,
        benchmark_value=0.5,
        benchmark_year="2022-2024",
        source="Census",
        source_url="https://census.gov/",
        statistic="rate",
        state=state,
        mask_variable=mask,
    )


def test_rate_level_divides_poor_by_observed_under_a_nullable_indicator():
    """A missing indicator leaves both the numerator and the denominator.

    Reading ``NaN > 0`` as "not poor" -- what the pre-fix path did -- keeps the
    unmeasured person in the denominator and deflates the published rate. The
    negative controls below are the two wrong answers that arithmetic gives.
    """
    import numpy as np

    # Five persons, one state. Person 2 and person 4 are unmeasured.
    poverty = np.array([1.0, 0.0, np.nan, 1.0, np.nan])
    sim = _FakePersonSim(
        {
            "in_poverty": poverty,
            "is_child": [1, 1, 1, 0, 1],
            "state_fips": [1, 1, 1, 1, 1],
        },
        weights=[10.0, 30.0, 50.0, 20.0, 40.0],
    )

    payload = reform_validation_payload(
        [],
        period=2024,
        simulate=lambda reform: sim,
        baseline_levels=[
            _nullable_rate_spec("overall"),
            _nullable_rate_spec("al_overall", state="AL"),
            _nullable_rate_spec("child", mask="is_child"),
        ],
    )
    rows = {r["id"]: r for r in payload["reforms"]}

    # Poor weight 10 + 20 = 30 over observed weight 10 + 30 + 20 = 60.
    assert rows["overall"]["microcosm"]["budget_effect"] == pytest.approx(0.5)
    # Negative control: poor over *all* persons, the pre-fix answer.
    assert rows["overall"]["microcosm"]["budget_effect"] != pytest.approx(30.0 / 150.0)
    # The state slice is the same population here, so it must agree.
    assert rows["al_overall"]["microcosm"]["budget_effect"] == pytest.approx(0.5)
    # Children observed: persons 0 and 1 (weights 10 + 30); poor among them 10.
    assert rows["child"]["microcosm"]["budget_effect"] == pytest.approx(0.25)
    # Negative control: the pre-fix child answer, 10 / (10 + 30 + 50 + 40).
    assert rows["child"]["microcosm"]["budget_effect"] != pytest.approx(10.0 / 130.0)


def test_fully_unobserved_rate_slice_serializes_as_json_null(tmp_path):
    """An empty observed denominator is a missing rate, not a 0% poverty rate.

    Before the fix this slice published ``0.0``: every ``NaN > 0`` flag was
    False while the all-True mask kept the denominator positive, so the
    ``denominator == 0`` branch was never reached. The failure was a
    plausible-looking number, not an error.
    """
    import numpy as np

    # AL (fips 1) is wholly unmeasured; CA (fips 6) is wholly observed.
    sim = _FakePersonSim(
        {
            "in_poverty": np.array([np.nan, np.nan, 1.0, 0.0]),
            "is_child": [1, 1, 1, 1],
            "state_fips": [1, 1, 6, 6],
        },
        weights=[10.0, 30.0, 20.0, 20.0],
    )

    payload = reform_validation_payload(
        [],
        period=2024,
        simulate=lambda reform: sim,
        baseline_levels=[
            _nullable_rate_spec("al_overall", state="AL"),
            _nullable_rate_spec("ca_overall", state="CA"),
        ],
    )
    rows = {r["id"]: r for r in payload["reforms"]}
    assert rows["al_overall"]["microcosm"]["budget_effect"] is None
    assert rows["al_overall"]["microcosm"]["baseline_total"] is None
    # Negative control: the observed slice still publishes a real rate.
    assert rows["ca_overall"]["microcosm"]["budget_effect"] == pytest.approx(0.5)

    path = write_reform_validation(payload, tmp_path / "reform_validation.json")
    raw = path.read_text()
    assert "NaN" not in raw
    written = json.loads(raw)
    by_id = {r["id"]: r for r in written["reforms"]}
    assert by_id["al_overall"]["microcosm"]["budget_effect"] is None
    assert by_id["ca_overall"]["microcosm"]["budget_effect"] == pytest.approx(0.5)


def test_write_reform_validation_refuses_a_bare_nan_rate(tmp_path):
    """Why the fix returns ``None`` rather than ``NaN``.

    ``write_reform_validation`` serializes with ``allow_nan=False``, so a bare
    ``NaN`` reaching a row refuses instead of publishing. ``None`` is the only
    value that both refuses to look like a rate and survives the writer.
    """
    payload = {
        "schema_version": REFORM_VALIDATION_SCHEMA_VERSION,
        "baseline_period": 2024,
        "scoring_window": "see per-reform jct.window",
        "out_of_sample_simulated": True,
        "reforms": [{"id": "x", "microcosm": {"budget_effect": float("nan")}}],
    }
    with pytest.raises(ValueError):
        write_reform_validation(payload, tmp_path / "reform_validation.json")


def test_rate_level_is_inert_on_a_boolean_indicator():
    """Regression: on today's engine ``in_poverty`` is ``value_type = bool``.

    With no missing cell, ``observed`` is all-True and ``raw == 1`` equals the
    old ``raw > 0``, so every published rate must be bit-for-bit what the
    pre-fix path produced. The expected values are recomputed here from the
    old formula rather than transcribed.
    """
    import numpy as np

    poverty = np.array([True, False, True, True])
    assert poverty.dtype == np.dtype(bool)
    weights = np.array([10.0, 30.0, 20.0, 20.0])
    child = np.array([1, 1, 0, 1])
    fips = np.array([1, 1, 6, 6])
    sim = _FakePersonSim(
        {"in_poverty": poverty, "is_child": child, "state_fips": fips},
        weights=weights,
    )

    def legacy_rate(state=None, mask=None):
        """The pre-fix aggregation, verbatim: ``> 0`` over an all-True mask."""
        flags = np.asarray(poverty) > 0
        keep = np.ones(len(flags), dtype=bool)
        if mask is not None:
            keep &= np.asarray(mask) > 0
        if state is not None:
            keep &= fips == state
        denominator = float(weights[keep].sum())
        if denominator == 0:
            return 0.0
        return float((flags[keep] * weights[keep]).sum() / denominator)

    payload = reform_validation_payload(
        [],
        period=2024,
        simulate=lambda reform: sim,
        baseline_levels=[
            _nullable_rate_spec("us_overall"),
            _nullable_rate_spec("al_overall", state="AL"),
            _nullable_rate_spec("ca_overall", state="CA"),
            _nullable_rate_spec("us_child", mask="is_child"),
            _nullable_rate_spec("al_child", state="AL", mask="is_child"),
        ],
    )
    rows = {r["id"]: r for r in payload["reforms"]}
    assert rows["us_overall"]["microcosm"]["budget_effect"] == pytest.approx(
        legacy_rate()
    )
    assert rows["al_overall"]["microcosm"]["budget_effect"] == pytest.approx(
        legacy_rate(state=1)
    )
    assert rows["ca_overall"]["microcosm"]["budget_effect"] == pytest.approx(
        legacy_rate(state=6)
    )
    assert rows["us_child"]["microcosm"]["budget_effect"] == pytest.approx(
        legacy_rate(mask=child)
    )
    assert rows["al_child"]["microcosm"]["budget_effect"] == pytest.approx(
        legacy_rate(state=1, mask=child)
    )
    # Pin the numbers too, so a shared bug in both formulas cannot pass.
    assert legacy_rate() == pytest.approx(50.0 / 80.0)
    assert legacy_rate(state=1) == pytest.approx(0.25)
    assert legacy_rate(state=6) == pytest.approx(1.0)
    assert legacy_rate(mask=child) == pytest.approx(0.5)
    assert legacy_rate(state=1, mask=child) == pytest.approx(0.25)


def test_rate_spec_validation_errors():
    from microcosm.build.us_runtime.reform_validation import BaselineLevelSpec

    common = dict(
        name="x",
        period=2024,
        benchmark_value=0.1,
        benchmark_year="2024",
        source="s",
        source_url="u",
    )
    with pytest.raises(ValueError):
        BaselineLevelSpec(id="bad", variable="in_poverty", statistic="share", **common)
    with pytest.raises(ValueError):
        BaselineLevelSpec(id="bad", variable=["a", "b"], statistic="rate", **common)
    with pytest.raises(ValueError):
        BaselineLevelSpec(
            id="bad",
            variable="in_poverty",
            statistic="rate",
            cap_variable="income_tax",
            **common,
        )


def test_shipped_spm_poverty_config_well_formed():
    from microcosm.build.us_runtime.reform_validation import (
        state_spm_poverty_level_specs,
    )

    specs = state_spm_poverty_level_specs()
    assert len(specs) == 104  # 51 jurisdictions x (overall, child) + 2 national
    ids = [s.id for s in specs]
    assert len(set(ids)) == len(ids)
    states = {s.state for s in specs if s.state}
    assert len(states) == 51
    for s in specs:
        assert s.statistic == "rate"
        assert s.variable == "in_poverty"
        assert 0.03 < s.benchmark_value < 0.25
        assert "census.gov" in s.source_url
        assert s.category == "Census state SPM"
        assert s.benchmark_score_type == "actual"
        if "child" in s.id:
            assert s.mask_variable == "is_child"
        else:
            assert s.mask_variable is None
    # Total-statistic rows keep the currency unit.
    payload = reform_validation_payload([], period=2024, simulate=None)
    assert payload["reforms"] == []


def test_default_simulate_factory_declares_county_spm_selection(monkeypatch, tmp_path):
    """Both release simulations name county SPM measurement explicitly.

    PolicyEngine-US 2.0.0 stopped inferring SPM geography from an absent
    county; the release H5 carries observed county FIPS, so the factory must
    declare county measurement on the baseline and on every reform rather
    than inherit whatever the engine default becomes.
    """

    import sys
    import types

    calls: list[dict[str, object]] = []

    class _RecordingMicrosimulation:
        def __init__(self, **kwargs: object) -> None:
            calls.append(dict(kwargs))

    class _RecordingDataset:
        def __init__(self, *, file_path: str) -> None:
            self.file_path = file_path

    fake_engine = types.ModuleType("policyengine_us")
    fake_engine.Microsimulation = _RecordingMicrosimulation
    fake_data = types.ModuleType("policyengine_us.data")
    fake_data.USSingleYearDataset = _RecordingDataset
    fake_engine.data = fake_data
    monkeypatch.setitem(sys.modules, "policyengine_us", fake_engine)
    monkeypatch.setitem(sys.modules, "policyengine_us.data", fake_data)

    dataset_path = tmp_path / "release.h5"
    simulate = reform_validation_module.default_simulate_factory(dataset_path)

    simulate(None)
    simulate("a reform")

    baseline, reformed = calls
    expected = {"geography_kind": "county"}
    assert reform_validation_module.US_RELEASE_SPM_SELECTION == expected
    assert baseline["spm"] == expected
    assert reformed["spm"] == expected
    assert "reform" not in baseline
    assert reformed["reform"] == "a reform"
    assert baseline["dataset"].file_path == str(dataset_path)
    assert reformed["dataset"].file_path == str(dataset_path)


def test_independent_repeals_on_release_records(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from tools import build_us_fiscal_refresh_release as builder

    specs = in_sample_reform_specs(period=2024)
    salt = specs[0]
    monkeypatch.setattr(builder, "load_default_reform_specs", lambda **kw: specs)
    monkeypatch.setattr(builder, "default_baseline_level_specs", tuple)
    monkeypatch.setattr(ReformValidationSpec, "build_reform", lambda self: self)
    result = SimpleNamespace(
        diagnostics=[SimpleNamespace(final_estimate=99, target=100)] * len(specs),
        problem=SimpleNamespace(targets=[SimpleNamespace(name=s.id) for s in specs]),
    )
    score = builder._reform_validation_consumer(result=result, release_id="test")
    calls = []

    class Simulation:
        def __init__(self, reform):
            self.reform = reform
            calls.append(reform)

        def calculate(self, measure, period):
            assert period == 2024
            if measure == "adjusted_gross_income":
                assert self.reform is None
                return np.array([50_000, 1_000_000])
            assert measure == "income_tax"
            return np.array([100, 200] if self.reform is None else [170, 190])

    payload = score(Simulation)
    assert payload["reforms"][0]["microcosm"]["budget_effect"] == 99
    report = payload["repeal_revenue"]
    assert report["simulated"]
    rows = {r["variable"]: r for r in report["rows"]}
    assert len(rows) == len(calls) - 1 == 8
    assert "deductible_mortgage_interest" in rows
    row = rows[salt.neutralized_variable]
    assert row["revenue"] == 60
    assert row["agi_at_least_1m_revenue"] == -10
    assert row["difference_pct"] == -40
    assert row["benchmark"]["fiscal_year"] == report["tax_year"] == 2024
    for variable in ("casualty_loss", "tip_income", "overtime_income"):
        missing = rows[f"{variable}_deduction"]
        assert missing["benchmark"] is missing["difference_pct"] is None
        assert missing["revenue"] == 60
    assert not score(None)["repeal_revenue"]["simulated"]

    def failing(reform):
        if reform == salt:
            raise RuntimeError("unavailable")
        return Simulation(reform)

    failed = score(failing)["repeal_revenue"]
    assert not failed["simulated"]
    assert failed["rows"][0]["error"] == "RuntimeError"
    assert failed["rows"][1]["revenue"] == 60


def test_empty_repeal_configuration_is_not_simulated():
    payload = reform_validation_payload([], period=2024, simulate=_FakeSim)
    assert not payload["repeal_revenue"]["simulated"]


def test_repeal_benchmark_requires_matching_metadata():
    from dataclasses import replace

    salt = in_sample_reform_specs(period=2024)[0]
    for invalid in (
        replace(salt, jct_source=" "),
        replace(salt, neutralized_variable="interest_deduction"),
        replace(salt, budget_measure="other"),
    ):
        with pytest.raises(ValueError, match="benchmark"):
            reform_validation_payload(
                [invalid], period=2024, in_sample_targets={salt.id: 1}
            )


def test_weighted_repeal_with_zero_or_missing_comparator(monkeypatch):
    import numpy as np

    from tools.build_us_fiscal_refresh_release import _PostExportValues

    specs = in_sample_reform_specs(period=2024)
    monkeypatch.setattr(ReformValidationSpec, "build_reform", lambda self: self)

    class Simulation:
        def __init__(self, reform):
            self.reform = reform

        def calculate(self, measure, period):
            if measure == "adjusted_gross_income":
                return np.array([999_999, 1_000_001])
            tax = [10, 30] if self.reform is None else [7, 31]
            return _PostExportValues(np.array(tax), np.array([2, 4]))

    report = reform_validation_payload(
        specs,
        period=2024,
        simulate=Simulation,
        in_sample_estimates={s.id: 99 for s in specs},
        in_sample_targets={specs[0].id: 0},
        include_repeals=True,
    )["repeal_revenue"]
    assert report["rows"][0]["benchmark"]["amount"] == 0
    assert report["rows"][1]["benchmark"] is None
    for row in report["rows"]:
        assert row["revenue"] == -2
        assert row["agi_at_least_1m_revenue"] == 4
        assert row["difference_pct"] is None

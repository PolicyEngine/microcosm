from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.check_registry import check_bindings
from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.uk_runtime.frs_brma import FRS_BRMA_OUTPUT_COLUMNS
from microcosm.build.uk_runtime.frs_household_draws import (
    FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS,
)
from microcosm.build.uk_runtime.frs_take_up import (
    FRS_TAKE_UP_OUTPUT_COLUMNS,
    uk_take_up_signal_gate,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.property_purchases import (
    MAIN_RESIDENCE_FLAG_COLUMNS,
    MAIN_RESIDENCE_PROBABILITY_COLUMN,
    MAIN_RESIDENCE_RATE_COLUMNS,
    PROPERTY_PURCHASES_OUTPUT_COLUMNS,
)

#: The UK checks' bindings by check name.
UK_BINDINGS = check_bindings("uk")


class _Contract:
    def rate(self, key: str, build_year: int | None = None) -> float:
        rates = {
            "child_benefit": 0.5,
            "child_benefit_opts_out_rate": 0.5,
            "pension_credit": 0.5,
            "universal_credit": 0.5,
            "tax_free_childcare": 0.5,
            "extended_childcare": 0.5,
            "extended_childcare_age_0_usage": 0.5,
            "extended_childcare_age_1_usage": 0.5,
            # Conditional on not claiming the extended hours: the fixture's
            # universal flag is its extended flag, so the nested marginal is
            # 0.5 + 0.5 * 0.0.
            "universal_childcare": 0.0,
            "targeted_childcare": 0.5,
            "uc_childcare_single": 0.5,
            "uc_childcare_couple": 0.5,
            "marriage_allowance": 0.5,
            "scp_under_6": 0.5,
            "scp_6_plus": 0.5,
        }
        return rates[key]


def _frame(*, brma_values=("LONDON_A", "LONDON_B")):
    n = 10
    household_ids = np.arange(1, n + 1)
    # Ten adults, one per unit, and four children under 2: two in units that
    # claim the working-parent hours (201 and 203), two in units that do not.
    person = pd.DataFrame(
        {
            "person_id": np.arange(101, 101 + n + 4),
            "person_benunit_id": [*range(201, 201 + n), 201, 203, 202, 204],
            "person_household_id": [*household_ids, 1, 3, 2, 4],
            "age": [30, 40] * 5 + [0, 1, 0, 1],
            "months_since_last_birthday": [0.0] * (n + 4),
            "is_uc_claimant": [True] * n + [False] * 4,
        }
    )
    benunit = pd.DataFrame(
        {"benunit_id": np.arange(201, 201 + n), "is_married": [False, True] * 5}
    )
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "household_weight": np.ones(n),
            "brma": [brma_values[index % len(brma_values)] for index in range(n)],
        }
    )
    alternating = np.array([True, False] * 5)
    for column in FRS_TAKE_UP_OUTPUT_COLUMNS:
        if column != "maximum_extended_childcare_hours_usage":
            benunit[column] = alternating
    people = np.array([True, False] * 7)
    person["would_claim_marriage_allowance"] = people
    person["would_claim_scp"] = people
    person["attends_private_school_random_draw"] = np.linspace(0.05, 0.95, n + 4)
    # One of the two claiming children uses the hours.
    person["max_free_entitlement_hours_used"] = [30.0] * n + [30.0, 0.0, 30.0, 30.0]
    for column in FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS:
        household[column] = alternating
    # The two purchase flags, each drawn from the household's own rate
    # (microcosm#1521): the rate column is the flag's target.
    for column in MAIN_RESIDENCE_FLAG_COLUMNS:
        household[column] = alternating
    for column in MAIN_RESIDENCE_RATE_COLUMNS:
        household[column] = 0.5
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2023",
    )


def test_take_up_gate_seeded_fixture_passes() -> None:
    result = uk_take_up_signal_gate(_frame(), contract=_Contract())

    assert result.passed is True
    assert "benunit.would_claim_tfc" in result.details
    # The Child Benefit flags are measured by their own stage gate
    # (microcosm#1063), like would_claim_pc (microcosm#1069) and
    # would_claim_uc (microcosm#1334).
    assert "benunit.would_claim_child_benefit" not in result.details
    assert "benunit.child_benefit_opts_out" not in result.details
    assert "benunit.would_claim_uc" not in result.details


def test_take_up_gate_constant_column_fails() -> None:
    frame = _frame()
    frame = frame.with_columns("benunit", would_claim_tfc=True)

    result = uk_take_up_signal_gate(frame, contract=_Contract())

    assert result.passed is False
    assert "constant column" in " ".join(result.failures)


def test_take_up_gate_out_of_band_share_fails() -> None:
    frame = _frame()
    frame = frame.with_columns("household", property_purchased=[True] * 9 + [False])

    result = uk_take_up_signal_gate(frame, contract=_Contract())

    assert result.passed is False
    assert "property_purchased" in " ".join(result.failures)


def _defects(flag: str):
    """One frame per defect the gate knows, each on ``flag`` alone."""

    entity, output = flag.split(".")
    constant = _frame().with_columns(entity, **{output: True})
    if output in MAIN_RESIDENCE_FLAG_COLUMNS:
        # The flag's target is its rate column's mean; all True at a rate of
        # 0.5 is constant and out of band at once.
        return {"constant column": constant}
    out_of_band = _frame()
    column = out_of_band.table(entity)[output]
    out_of_band = out_of_band.with_columns(
        entity, **{output: [True] * (len(column) - 1) + [False]}
    )
    return {"constant column": constant, "differs from": out_of_band}


@pytest.mark.parametrize(
    "flag",
    [
        "household.property_purchased",
        "household.main_residential_property_purchased_is_first_home",
        "benunit.would_claim_tfc",
        "person.would_claim_marriage_allowance",
    ],
)
def test_a_diagnostic_flag_s_defects_are_recorded_and_never_fail(flag: str) -> None:
    """The rule of ``diagnostic_outputs``, for any measured flag: the defect
    that fails the gate is the finding the gate records when the flag is
    named diagnostic, and the other flags are judged as before."""

    for needle, frame in _defects(flag).items():
        judged = uk_take_up_signal_gate(frame, contract=_Contract())
        assert judged.passed is False
        assert any(flag in failure and needle in failure for failure in judged.failures)
        assert "diagnostic" not in judged.details[flag]

        recorded = uk_take_up_signal_gate(
            frame, contract=_Contract(), diagnostic_outputs=[flag]
        )
        assert recorded.passed is True
        assert recorded.failures == ()
        row = recorded.details[flag]
        assert row["diagnostic"] is True
        assert list(row["diagnostic_findings"]) == [
            failure for failure in judged.failures if failure.startswith(flag)
        ]
        # The measurement is the same either way.
        assert {
            key: value for key, value in row.items() if not key.startswith("diagnostic")
        } == judged.details[flag]

    # A clean diagnostic flag records no finding, and a defect elsewhere
    # still fails the gate.
    clean = uk_take_up_signal_gate(
        _frame(), contract=_Contract(), diagnostic_outputs=[flag]
    )
    assert clean.passed is True
    assert clean.details[flag]["diagnostic_findings"] == []
    other = "benunit.would_claim_targeted_childcare"
    broken = _frame().with_columns("benunit", would_claim_targeted_childcare=True)
    assert (
        uk_take_up_signal_gate(
            broken, contract=_Contract(), diagnostic_outputs=[flag]
        ).passed
        is False
    ), other


def test_diagnostic_outputs_must_name_measured_flags() -> None:
    with pytest.raises(ValueError, match="does not measure"):
        uk_take_up_signal_gate(
            _frame(), contract=_Contract(), diagnostic_outputs=["household.brma"]
        )
    with pytest.raises(ValueError, match="not one string"):
        uk_take_up_signal_gate(
            _frame(),
            contract=_Contract(),
            diagnostic_outputs="household.property_purchased",
        )


def test_a_flag_is_diagnostic_at_the_terminal_gate_where_its_stage_gate_is() -> None:
    """One decision, declared in two entries of the gate file, which must
    agree: the terminal gate's ``diagnostic_outputs`` are the flags of the
    stage gates that are diagnostic, and the packaged gate runs with them."""

    from microcosm.build import load_country_spec

    entries = {entry.id: entry for entry in load_country_spec("uk").gates.gates}
    terminal = entries["uk_take_up_signal"]
    assert terminal.criticality == "release_blocking"
    at_stages = {
        output
        for gate_id in _SIGNAL_STAGE_GATES.values()
        if entries[gate_id].criticality == "diagnostic"
        for output in entries[gate_id].parameters["outputs"]
    }
    assert set(terminal.parameters["diagnostic_outputs"]) == at_stages
    assert at_stages == {
        f"household.{column}" for column in MAIN_RESIDENCE_FLAG_COLUMNS
    }
    binding = check_bindings("uk")["uk_take_up_signal"]
    assert set(terminal.parameters) <= binding.parameter_keys

    frame = _frame().with_columns("household", property_purchased=False)
    result = uk_take_up_signal_gate(
        frame, contract=_Contract(), **dict(terminal.parameters)
    )
    assert result.passed is True
    assert result.details["household.property_purchased"]["diagnostic_findings"]


def test_brma_enum_domain_binding_fails_off_domain() -> None:
    binding = UK_BINDINGS["uk_enum_domain"]
    result = binding.evaluate(
        EvidenceContext(
            frame=_frame(brma_values=("LONDON_A", "OFF_DOMAIN")),
            artifacts={"brma_enum_domain": ("LONDON_A", "LONDON_B")},
        ),
        {"columns": ("brma",)},
    )

    assert result.passed is False
    # The failure names the column and its domain, never the value outside it
    # (C-32, microcosm#931).
    assert result.failures == ("brma: a value lies outside the engine's enum domain.",)
    assert result.details["columns_outside_domain"] == ["brma"]
    assert "OFF_DOMAIN" not in repr(result)


def test_student_loan_enum_domain_binding_resolves_person_column() -> None:
    frame = _frame()
    frame = frame.with_columns("person", student_loan_plan=["NONE"] * 13 + ["PLAN_4"])
    binding = UK_BINDINGS["uk_enum_domain"]

    result = binding.evaluate(
        EvidenceContext(
            frame=frame,
            artifacts={
                "student_loan_plan_enum_domain": (
                    "NONE",
                    "PLAN_1",
                    "PLAN_2",
                    "PLAN_5",
                )
            },
        ),
        {"columns": ("student_loan_plan",)},
    )

    assert result.passed is False
    assert result.failures == (
        "student_loan_plan: a value lies outside the engine's enum domain.",
    )
    assert result.details["columns_outside_domain"] == ["student_loan_plan"]
    assert "PLAN_4" not in repr(result)


def test_gate_registry_vocabulary_round_trip() -> None:
    assert "uk_take_up_signal" in UK_BINDINGS
    assert "uk_enum_domain" in UK_BINDINGS
    assert FRS_BRMA_OUTPUT_COLUMNS == ("brma",)


def test_take_up_gate_leaves_universal_credit_to_its_stage_gate() -> None:
    """would_claim_uc is set by award band and family type (microcosm#1334).

    Its share of the age population is no longer a contract rate, so even a
    constant flag is not this gate's to fail; uk_stage_uc_take_up measures it.
    """

    frame = _frame()
    frame = frame.with_columns("benunit", would_claim_uc=True)

    result = uk_take_up_signal_gate(frame, contract=_Contract())

    assert result.passed is True
    assert "benunit.would_claim_uc" not in result.details


def test_take_up_gate_measures_under_two_usage_over_claiming_children() -> None:
    result = uk_take_up_signal_gate(_frame(), contract=_Contract())

    details = result.details["person.max_free_entitlement_hours_used"]
    # Two children under 2 in claiming units, one of whom uses the hours; the
    # children in units that do not claim keep 30 hours and are not counted.
    assert details["population_units"] == 2
    assert details["weighted_share"] == 0.5
    assert details["target"] == 0.5

    frame = _frame()
    frame = frame.replace_tables(
        person=frame.table("person").drop(columns=["max_free_entitlement_hours_used"])
    )
    missing = uk_take_up_signal_gate(frame, contract=_Contract())
    assert missing.passed is False
    assert "max_free_entitlement_hours_used: missing" in " ".join(missing.failures)


class _OffRateContract(_Contract):
    """The fixture's realised shares are 0.5; these rates sit 0.075 above them."""

    def rate(self, key: str, build_year: int | None = None) -> float:
        if key in (
            "extended_childcare_age_0_usage",
            "extended_childcare_age_1_usage",
        ):
            return 0.575
        return super().rate(key, build_year)


def _off_rate_frame():
    """The fixture with the purchase probability 0.075 above the flag's share."""

    return _frame().with_columns(
        "household", **{MAIN_RESIDENCE_PROBABILITY_COLUMN: 0.575}
    )


def test_take_up_gate_holds_under_two_usage_to_its_own_bound() -> None:
    usage = "person.max_free_entitlement_hours_used"

    shared = uk_take_up_signal_gate(_off_rate_frame(), contract=_OffRateContract())
    assert any(usage in failure for failure in shared.failures)
    assert shared.details[usage]["maximum_share_deviation"] == 0.05

    own = uk_take_up_signal_gate(
        _off_rate_frame(),
        contract=_OffRateContract(),
        under_two_usage_maximum_share_deviation=0.1,
    )
    # The under-2 share is inside its own bound; every other flag keeps the
    # shared one, so the household draw 0.075 off its rate still fails.
    assert not any(usage in failure for failure in own.failures)
    assert own.details[usage]["maximum_share_deviation"] == 0.1
    assert (
        own.details["household.property_purchased"]["maximum_share_deviation"] == 0.05
    )
    assert any("household.property_purchased" in failure for failure in own.failures)


# María's ruling of 2026-10-29 (microcosm#1095): every flag the terminal gate
# measures is checked at its drawing stage too, at the stage's weights.
_SIGNAL_STAGE_GATES = {
    "frs_take_up": "uk_stage_frs_take_up_signal",
    "frs_person_draws": "uk_stage_frs_person_draws_take_up_signal",
    "property_purchases": "uk_stage_property_purchases_take_up_signal",
    "childcare_copy_take_up": "uk_stage_childcare_copy_take_up_signal",
}
#: The stages whose signal gate records and never blocks.
_DIAGNOSTIC_SIGNAL_STAGES = frozenset({"property_purchases"})


def _stage_signal_outputs() -> dict[str, tuple[tuple[str, str, str], ...]]:
    from microcosm.build.uk_runtime.frs_person_draws import (
        FRS_PERSON_DRAW_OUTPUT_COLUMNS,
    )
    from microcosm.build.uk_runtime.frs_take_up import (
        UKFRSTakeUpStageTransform,
        take_up_signal_outputs,
    )

    return {
        "frs_take_up": take_up_signal_outputs(
            UKFRSTakeUpStageTransform.output_columns()
        ),
        "frs_person_draws": take_up_signal_outputs(FRS_PERSON_DRAW_OUTPUT_COLUMNS),
        # The two purchase flags, drawn from each household's own rate
        # since microcosm#1521.
        "property_purchases": take_up_signal_outputs(PROPERTY_PURCHASES_OUTPUT_COLUMNS),
    }


def _stage_gate_parameters(stage: str) -> dict[str, object]:
    from microcosm.build import load_country_spec

    entries = {entry.id: entry for entry in load_country_spec("uk").gates.gates}
    entry = entries[_SIGNAL_STAGE_GATES[stage]]
    # The entry evaluates the take-up signal receipt check.
    assert entry.gate == "uk_stage_take_up_signal"
    # The copy stage and the property purchases run after the assembled
    # boundary (area_brma, in frs_brma's place since microcosm#931).
    assert entry.phase == (
        "spine.transferred"
        if stage in ("childcare_copy_take_up", "property_purchases")
        else "spine.assembled"
    )
    # The two main-home purchase flags' check is a diagnostic (María's ruling
    # of 2026-12-21, microcosm#1521); every other stage's blocks.
    blocks = stage not in _DIAGNOSTIC_SIGNAL_STAGES
    assert entry.criticality == ("release_blocking" if blocks else "diagnostic")
    assert entry.evidence_absent_blocks is blocks
    return dict(entry.parameters)


def test_each_terminal_flag_is_checked_once_at_its_drawing_stage() -> None:
    from microcosm.build.uk_runtime.frs_take_up import UK_TAKE_UP_SIGNAL_OUTPUTS

    by_stage = _stage_signal_outputs()
    drawn = [row for rows in by_stage.values() for row in rows]
    assert sorted(drawn) == sorted(UK_TAKE_UP_SIGNAL_OUTPUTS)
    assert len(drawn) == len(set(drawn))
    for stage, rows in by_stage.items():
        parameters = _stage_gate_parameters(stage)
        assert parameters["stage"] == stage
        # The gate's declared flags are the stage's, in the terminal gate's
        # order, so a receipt that drops one fails closed.
        assert list(parameters["outputs"]) == [
            f"{entity}.{output}" for entity, output, _ in rows
        ]
        # The terminal gate's bounds until a spine receipt measures the stage.
        assert parameters["maximum_share_deviation"] == 0.05
    assert (
        _stage_gate_parameters("frs_take_up")["under_two_usage_maximum_share_deviation"]
        == 0.1
    )


def _receipt(frame, stage: str) -> dict[str, object]:
    from microcosm.build.uk_runtime.frs_take_up import uk_take_up_signal_receipt

    return uk_take_up_signal_receipt(
        frame, outputs=_stage_signal_outputs()[stage], contract=_Contract()
    )


def _stage_gate(stage: str, receipt: dict[str, object]):
    from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate

    return uk_stage_health_gate(
        evidence={"stage": stage, "take_up_signal": receipt},
        stage=stage,
        check="take_up_signal",
        parameters=_stage_gate_parameters(stage),
    )


def test_stage_receipt_counts_support_and_values_in_clone_zero() -> None:
    """Each geographic clone draws its own flags, so the receipt counts a
    flag's population support and its distinct values in clone 0's rows, as
    one clone counts them, while the shares are measured over every clone
    (microcosm#931)."""

    from microcosm.build.uk_runtime.frs_take_up import (
        UK_EXTENDED_CHILDCARE_OUTPUT,
        geographic_clone_zero_rows,
    )
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    one = {row["output"]: row for row in _receipt(_frame(), "frs_take_up")["flags"]}
    frame = clone_first_frame(_frame(), 3)
    benunit = frame.table("benunit")
    clone = benunit["benunit_id"].to_numpy() // 10**9
    # Clones 1 and 2 claim the working-parent hours in every unit, so their
    # under-2s join the usage population in households clone 0 leaves out.
    benunit.loc[clone > 0, UK_EXTENDED_CHILDCARE_OUTPUT] = True
    # Clone 0 claims Tax-Free Childcare in every unit; the others alternate.
    benunit.loc[clone == 0, "would_claim_tfc"] = True
    frame = frame.replace_tables(benunit=benunit)
    rows = {row["output"]: row for row in _receipt(frame, "frs_take_up")["flags"]}

    usage = rows["person.max_free_entitlement_hours_used"]
    assert (
        usage["population_support"]
        == one["person.max_free_entitlement_hours_used"]["population_support"]
    )
    assert usage["weighted_share"] == "<3"
    assert rows["benunit.would_claim_tfc"]["distinct_values"] == 1
    assert (
        rows["benunit.would_claim_tfc"]["population_support"]
        == one["benunit.would_claim_tfc"]["population_support"]
    )
    failures = _stage_gate("frs_take_up", _receipt(frame, "frs_take_up")).failures
    assert any("would_claim_tfc is constant" in failure for failure in failures)
    # Each row reads its household's clone: people, units and households.
    for entity, ids in (
        ("household", "household_id"),
        ("benunit", "benunit_id"),
        ("person", "person_id"),
    ):
        zero = geographic_clone_zero_rows(frame, entity)
        assert (zero == (frame.table(entity)[ids].to_numpy() // 10**9 == 0)).all()
        assert geographic_clone_zero_rows(_frame(), entity).all()


def test_stage_receipt_counts_nesting_breaks_in_source_households() -> None:
    """A unit claiming the extended hours without the universal ones is
    counted by its source household over every clone, so one household's
    three clones read as one does, where a count of rows would leave the
    small cell (microcosm#931)."""

    from microcosm.build.uk_runtime.frs_take_up import (
        UK_EXTENDED_CHILDCARE_OUTPUT,
        UK_UNIVERSAL_CHILDCARE_OUTPUT,
    )
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    def broken():
        frame = _frame()
        benunit = frame.table("benunit")
        unit = benunit["benunit_id"].eq(201)
        benunit.loc[unit, UK_EXTENDED_CHILDCARE_OUTPUT] = True
        benunit.loc[unit, UK_UNIVERSAL_CHILDCARE_OUTPUT] = False
        return frame.replace_tables(benunit=benunit)

    nested = {}
    for clones in (1, 3):
        frame = broken() if clones == 1 else clone_first_frame(broken(), clones)
        receipt = _receipt(frame, "frs_take_up")
        rows = {row["output"]: row for row in receipt["flags"]}
        nested[clones] = rows["benunit.would_claim_universal_childcare"][
            "extended_without_universal_units"
        ]
        failures = _stage_gate("frs_take_up", receipt).failures
        assert any("source household(s) claim the extended" in f for f in failures)
    assert nested[3] == nested[1] == "<3"


def test_stage_receipt_withholds_a_share_other_clones_carry_on_one_household() -> None:
    """The share and the target are measured over every clone, so they are
    withheld where one or two source households carry the population over
    every clone, though clone 0 carries none of it and its printed support
    is 0 (microcosm#931)."""

    from microcosm.build.uk_runtime.frs_take_up import UK_EXTENDED_CHILDCARE_OUTPUT
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    frame = clone_first_frame(_frame(), 3)
    benunit = frame.table("benunit")
    # Only clone 1's copy of unit 201 claims the working-parent hours, so the
    # under-2 usage population is one child of one source household, none of
    # them in clone 0.
    benunit[UK_EXTENDED_CHILDCARE_OUTPUT] = benunit["benunit_id"].eq(201 + 10**9)
    frame = frame.replace_tables(benunit=benunit)
    usage = {row["output"]: row for row in _receipt(frame, "frs_take_up")["flags"]}[
        "person.max_free_entitlement_hours_used"
    ]

    assert "unmeasured" not in usage
    assert usage["population_support"] == 0
    assert usage["weighted_share"] == "<3"
    assert usage["target"] == "<3"


def test_stage_receipt_measures_drawn_flags_and_withholds_thin_populations() -> None:
    receipt = _receipt(_frame(), "frs_take_up")
    rows = {row["output"]: row for row in receipt["flags"]}

    tfc = rows["benunit.would_claim_tfc"]
    # Ten benefit units in ten households carry the flag's population.
    assert tfc["population_support"] == "10-29"
    assert tfc["weighted_share"] == 0.5
    assert tfc["target"] == 0.5
    assert tfc["distinct_values"] == 2
    assert (
        rows["benunit.would_claim_universal_childcare"][
            "extended_without_universal_units"
        ]
        == 0
    )
    usage = rows["person.max_free_entitlement_hours_used"]
    # Two children in two households: below the disclosure floor, so neither
    # the share nor the age-weighted target is given, and the gate flags the
    # flag unchecked rather than failing (María's ruling of 2026-10-26); the
    # terminal gate still measures it at the calibrated weights.
    assert usage["under_two_usage"] is True
    assert usage["weighted_share"] == "<3"
    assert usage["target"] == "<3"
    result = _stage_gate("frs_take_up", receipt)
    assert result.passed is True, result.failures
    assert result.details["flags_withheld_unchecked"] == [
        "person.max_free_entitlement_hours_used"
    ]
    # A share that is neither measured nor withheld still fails.
    broken = {
        **receipt,
        "flags": [
            {**row, "weighted_share": "n/a"}
            if row["output"] == "benunit.would_claim_tfc"
            else row
            for row in receipt["flags"]
        ],
    }
    assert any(
        "not a measured share" in f for f in _stage_gate("frs_take_up", broken).failures
    )


def test_stage_take_up_signal_gate_passes_and_names_each_defect() -> None:
    frame = _frame()
    passed = _stage_gate("property_purchases", _receipt(frame, "property_purchases"))
    assert passed.passed is True
    assert passed.details["household.property_purchased"]["absolute_deviation"] == 0

    frame = frame.with_columns("household", property_purchased=[True] * 9 + [False])
    off = _stage_gate("property_purchases", _receipt(frame, "property_purchases"))
    assert off.passed is False
    assert any(
        "household.property_purchased's weighted share 0.9000" in f
        for f in off.failures
    )

    frame = _frame()
    frame = frame.with_columns("person", would_claim_scp=True)
    constant = _stage_gate("frs_person_draws", _receipt(frame, "frs_person_draws"))
    assert constant.passed is False
    assert any("would_claim_scp is constant" in f for f in constant.failures)

    receipt = _receipt(_frame(), "property_purchases")
    receipt["flags"] = receipt["flags"][1:]
    omitted = _stage_gate("property_purchases", receipt)
    assert omitted.passed is False
    assert any("omits the declared flags" in f for f in omitted.failures)


def test_the_household_draw_stage_draws_no_flag_the_signal_gate_reads() -> None:
    """The stage keeps one stored uniform; the two purchase flags it drew are
    the property purchases stage's (microcosm#1521), whose own test runs the
    stage and reads its receipt."""

    from microcosm.build.uk_runtime.frs_take_up import take_up_signal_outputs

    assert take_up_signal_outputs(FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS) == ()


def test_a_flag_drawn_from_a_stored_rate_is_held_to_the_rate_s_weighted_mean() -> None:
    """The purchase flags' target is the weighted mean of the rate column they
    are drawn from, so the receipt needs no contract for them."""

    from microcosm.build.uk_runtime.frs_take_up import uk_take_up_signal_receipt

    frame = _frame()
    frame = frame.with_columns(
        "household",
        **{
            MAIN_RESIDENCE_PROBABILITY_COLUMN: np.linspace(
                0.1, 0.5, frame.n("household")
            )
        },
    )
    receipt = uk_take_up_signal_receipt(
        frame, outputs=_stage_signal_outputs()["property_purchases"], contract=None
    )
    targets = {row["output"]: row["target"] for row in receipt["flags"]}
    assert targets["household.property_purchased"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="needs the contract"):
        uk_take_up_signal_receipt(
            frame, outputs=_stage_signal_outputs()["frs_person_draws"], contract=None
        )


def test_the_copy_stage_checks_the_childcare_flags_it_redraws() -> None:
    """childcare_copy_take_up re-draws five of frs_take_up's flags for the
    copies, so its own stage gate measures them again after the re-draw."""
    from microcosm.build.uk_runtime.childcare_copy_take_up import (
        CHILDCARE_COPY_TAKE_UP_REWRITES,
    )
    from microcosm.build.uk_runtime.frs_take_up import take_up_signal_outputs

    redrawn = take_up_signal_outputs(CHILDCARE_COPY_TAKE_UP_REWRITES)
    assert set(redrawn) <= set(_stage_signal_outputs()["frs_take_up"])
    parameters = _stage_gate_parameters("childcare_copy_take_up")
    assert parameters["stage"] == "childcare_copy_take_up"
    assert list(parameters["outputs"]) == [
        f"{entity}.{output}" for entity, output, _ in redrawn
    ]
    assert parameters["maximum_share_deviation"] == 0.05
    assert parameters["under_two_usage_maximum_share_deviation"] == 0.1


def test_the_spine_battery_runs_each_take_up_stage_gate() -> None:
    """Each stage-time take-up gate is in the spine battery's scope and runs
    through the binding of its check, ``uk_stage_take_up_signal``, on its
    stage's receipt."""
    from test_support.microcosm_build.uk_check_parts import uk_part_ids

    frame = _frame()
    drawing = ("frs_take_up", "frs_person_draws", "property_purchases")
    evidence = {
        stage: {"stage": stage, "take_up_signal": _receipt(frame, stage)}
        for stage in drawing
    }
    binding = UK_BINDINGS["uk_stage_take_up_signal"]
    for stage, gate_id in _SIGNAL_STAGE_GATES.items():
        assert gate_id in uk_part_ids("spine")
        parameters = _stage_gate_parameters(stage)
        assert set(parameters) <= binding.parameter_keys
        if stage not in evidence:
            # The copy stage's receipt needs copies: its own test runs it.
            continue
        result = binding.evaluate(
            EvidenceContext(artifacts={"stage_evidence": evidence}), parameters
        )
        assert result.passed, (stage, result.failures)

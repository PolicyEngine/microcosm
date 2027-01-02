"""The SPI employment shell: which rows it redraws, how, and what its receipt and gate say."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build import load_country_spec
from microcosm.build.uk_runtime.household_lineage import GEOGRAPHIC_FOLD_EVIDENCE
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.spi_employment_shell import (
    UK_SPI_EMPLOYMENT_SHELL_OPERATION,
    UK_SPI_EMPLOYMENT_SHELL_REWRITES,
    UKSPIEmploymentShellStageTransform,
    _assert_stage_parameters,
    drawn_rows,
    impute_spi_employment_shell,
)
from microcosm.build.uk_runtime.stage_health import uk_stage_health_gate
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
    on_this_machine,
)
from test_support.microcosm_build.uk_geographic_clones import with_geographic_clones
from test_support.microcosm_build.uk_spi_employment_shell import employment_shell_tables

STAGE = "spi_employment_shell"


@pytest.fixture(scope="module")
def tables():
    return employment_shell_tables()


@pytest.fixture(scope="module")
def shell(tables):
    person, household, weights = tables
    return impute_spi_employment_shell(person, household, weights, boosted_max_iter=60)


def _stage():
    return next(s for s in load_country_spec("uk").sources.stages if s.stage == STAGE)


def test_the_packaged_stage_matches_the_module_contract() -> None:
    stage = _stage()
    _assert_stage_parameters(stage)
    assert tuple(stage.rewrites) == UK_SPI_EMPLOYMENT_SHELL_REWRITES
    assert stage.outputs == ()


def test_a_drifted_setting_is_refused() -> None:
    stage = _stage()
    drifted = copy.deepcopy(dict(stage.operations[0].parameters))
    drifted["occupation"]["boosted_weight"] = 1.0
    operation = type(stage.operations[0])(
        kind=stage.operations[0].kind, parameters=drifted
    )
    changed = type(stage)(**{**stage.__dict__, "operations": (operation,)})
    with pytest.raises(ValueError, match="parameters drifted"):
        _assert_stage_parameters(changed)


def test_frs_rows_and_undrawn_rows_are_unchanged(tables, shell) -> None:
    person, _, _ = tables
    person_out, _ = shell
    drawn = drawn_rows(person)
    pd.testing.assert_frame_equal(person.loc[~drawn], person_out.loc[~drawn])
    untouched = [c for c in person.columns if c not in UK_SPI_EMPLOYMENT_SHELL_REWRITES]
    pd.testing.assert_frame_equal(person[untouched], person_out[untouched])


def test_drawn_pay_moves_the_occupation(tables, shell) -> None:
    person, _, _ = tables
    person_out, _ = shell
    drawn = drawn_rows(person)
    before = person.loc[drawn, "soc2020_major_group"]
    after = person_out.loc[drawn, "soc2020_major_group"]
    # The copies' twins are low paid; their drawn pay is high, and in the
    # planted ladder the highest pay goes with managers.
    assert (before == "MANAGERS_DIRECTORS_AND_SENIOR_OFFICIALS").mean() < 0.1
    assert (after == "MANAGERS_DIRECTORS_AND_SENIOR_OFFICIALS").mean() > 0.6
    assert (after != "NONE").all()


def test_rows_with_neither_an_occupation_nor_work_keep_none(tables, shell) -> None:
    person, _, _ = tables
    person_out, receipt = shell
    idle = (
        person["person_is_spi_income_recipient"]
        & (person["soc2020_major_group"] == "NONE")
        & (person["hmrc_spi_pay"] <= 0)
        & (person["self_employment_income"] <= 0)
    )
    assert idle.any()
    assert (person_out.loc[idle, "soc2020_major_group"] == "NONE").all()
    assert receipt["drawn"]["kept_no_occupation"] == "3-9"


def test_copied_pairs_come_from_donors_of_the_drawn_group_and_own_status(
    tables, shell
) -> None:
    person, household, weights = tables
    person_out, _ = shell
    frs = person["person_household_id"].isin(
        household.loc[household["household_support_channel"] == "frs", "household_id"]
    ) & (person["soc2020_major_group"] != "NONE")
    donors = set(
        zip(
            person.loc[frs, "soc2020_major_group"],
            person.loc[frs, "employment_status"],
            person.loc[frs, "sic_industry_division"],
            person.loc[frs, "employment_sector"],
            strict=True,
        )
    )
    drawn = drawn_rows(person)
    for copied in zip(
        person_out.loc[drawn, "soc2020_major_group"],
        person_out.loc[drawn, "employment_status"],
        person_out.loc[drawn, "sic_industry_division"],
        person_out.loc[drawn, "employment_sector"],
        strict=True,
    ):
        assert copied in donors


def test_a_row_draws_only_groups_its_status_group_holds(tables) -> None:
    person, household, weights = tables
    changed = person.copy()
    frs = changed["person_household_id"].isin(
        household.loc[household["household_support_channel"] == "frs", "household_id"]
    )
    managers = (
        changed["soc2020_major_group"] == "MANAGERS_DIRECTORS_AND_SENIOR_OFFICIALS"
    )
    self_employed = changed["employment_status"] == "FT_SELF_EMPLOYED"
    changed.loc[frs & managers & self_employed, "employment_status"] = "FT_EMPLOYED"
    out, receipt = impute_spi_employment_shell(
        changed, household, weights, boosted_max_iter=60
    )
    drawn = drawn_rows(changed) & (changed["employment_status"] == "FT_SELF_EMPLOYED")
    assert drawn.any()
    assert not (
        out.loc[drawn, "soc2020_major_group"]
        == "MANAGERS_DIRECTORS_AND_SENIOR_OFFICIALS"
    ).any()
    assert receipt["industry_copy"]["restricted_draws"] not in (0, "<3")
    assert receipt["industry_copy"]["donors_of_another_status_group"] == 0


def test_a_recipients_pay_predictor_is_the_tape_pay(tables) -> None:
    from microcosm.build.uk_runtime.spi_employment_shell import _person_table

    person, household, _ = tables
    changed = person.assign(
        employment_income=person["employment_income"]
        + 40_000.0 * person["person_is_spi_income_recipient"]
    )
    table = _person_table(changed, household)
    recipient = person["person_is_spi_income_recipient"].to_numpy()
    np.testing.assert_allclose(
        table.loc[recipient, "employment_income"],
        person.loc[recipient, "hmrc_spi_pay"],
    )
    np.testing.assert_allclose(
        table.loc[~recipient, "employment_income"],
        person.loc[~recipient, "employment_income"],
    )


def test_draws_are_keyed_on_each_persons_id(tables, shell) -> None:
    person, household, weights = tables
    person_out, _ = shell
    order = np.random.default_rng(3).permutation(len(person))
    shuffled_out, _ = impute_spi_employment_shell(
        person.iloc[order], household, weights, boosted_max_iter=60
    )
    pd.testing.assert_frame_equal(
        shuffled_out.sort_index(), person_out.sort_index(), check_like=True
    )


def test_the_receipt_is_finite_json_with_banded_counts(shell) -> None:
    _, receipt = shell
    json.dumps(receipt, sort_keys=True, allow_nan=False)
    held_out = receipt["held_out"]
    assert held_out["status"] == "measured"
    assert set(held_out["log_loss"]) == {"model", "boosted", "spline_logit", "marginal"}
    assert held_out["calibration_outcome"] == "cross_fitted"
    assert receipt["training"]["source_households"] == 1500
    copy = receipt["industry_copy"]
    assert copy["cell"] == "group_and_status_group"
    assert copy["donors_of_another_status_group"] == 0
    assert copy["restricted_draws"] == 0
    assert copy["held_out"]["status"] == "measured"
    for band in held_out["pay_bands"].values():
        assert band["support"] in {"<3", "3-9", "10-29", "30+"} or band["support"] == 0


def test_too_few_households_per_group_leave_the_evidence_unmeasured() -> None:
    person, household, weights = employment_shell_tables(n_frs=18, n_spi=6, seed=5)
    person_out, receipt = impute_spi_employment_shell(
        person, household, weights, boosted_max_iter=5
    )
    assert receipt["held_out"]["status"] == "not_measured"
    assert (person_out.loc[drawn_rows(person), "soc2020_major_group"] != "NONE").all()


def test_a_child_status_among_drawn_rows_is_refused(tables) -> None:
    person, household, weights = tables
    broken = person.copy()
    row = np.flatnonzero(drawn_rows(person))[0]
    broken.loc[broken.index[row], "employment_status"] = "CHILD"
    with pytest.raises(ValueError, match="no occupation status group"):
        impute_spi_employment_shell(broken, household, weights, boosted_max_iter=5)


def test_an_frs_row_marked_as_an_spi_recipient_is_refused(tables) -> None:
    person, household, weights = tables
    broken = person.copy()
    broken.loc[broken.index[0], "person_is_spi_income_recipient"] = True
    with pytest.raises(ValueError, match="FRS-channel row"):
        impute_spi_employment_shell(broken, household, weights, boosted_max_iter=5)


def test_the_declared_settings_are_the_measured_blend() -> None:
    occupation = UK_SPI_EMPLOYMENT_SHELL_OPERATION["occupation"]
    assert occupation["boosted_weight"] == 0.5
    assert occupation["boosted"]["learning_rate"] == 0.05
    assert occupation["logit"]["n_knots"] == 6
    assert UK_SPI_EMPLOYMENT_SHELL_OPERATION["industry"]["neighbours"] == 50


# --- the occupation_redraw stage-health gate ---------------------------------

#: The receipt check the stage's entry evaluates, declared as the check
#: ``uk_stage_occupation_redraw``.
_CHECK = "occupation_redraw"


def _gate_parameters() -> dict:
    gates = load_country_spec("uk").gates
    entry = next(e for e in gates.gates if e.id == "uk_stage_spi_employment_shell_fit")
    assert (entry.gate, entry.phase) == (f"uk_stage_{_CHECK}", "spine.transferred")
    assert entry.population_fact_check and entry.evidence_absent_blocks
    return dict(entry.parameters)


def _evidence(**overrides) -> dict:
    held_out = {
        "status": "measured",
        "log_loss": {
            "model": 1.82,
            "boosted": 1.83,
            "spline_logit": 1.835,
            "marginal": 2.12,
        },
        "calibration_slope": 1.01,
        "calibration_outcome": "cross_fitted",
        "pay_band_share_gap_mean": 0.013,
        "status_group_share_gap_max": 0.012,
    }
    held_out.update(overrides)
    return {"stage": STAGE, "held_out": held_out}


def _gate(evidence: dict):
    parameters = _gate_parameters()
    return uk_stage_health_gate(
        evidence=evidence,
        stage=STAGE,
        check=_CHECK,
        parameters=parameters,
    )


def test_the_gate_passes_the_measured_blend() -> None:
    assert _gate(_evidence()).passed


@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {
                "log_loss": {
                    "model": 2.0,
                    "boosted": 2.0,
                    "spline_logit": 2.05,
                    "marginal": 2.12,
                }
            },
            "below the constant",
        ),
        (
            {
                "log_loss": {
                    "model": 1.84,
                    "boosted": 1.82,
                    "spline_logit": 1.86,
                    "marginal": 2.12,
                }
            },
            "better learner",
        ),
        ({"calibration_slope": 1.3}, "outside"),
        (
            {
                "calibration_slope": None,
                "calibration_outcome": "cross_fitted_class_rates",
            },
            "could not be fitted",
        ),
        ({"pay_band_share_gap_mean": 0.05}, "pay bands"),
        ({"status_group_share_gap_max": 0.05}, "status group"),
        ({"status": "not_measured", "reason": "thin"}, "not measured"),
    ],
)
def test_each_bound_fails_the_gate(overrides, message) -> None:
    result = _gate(_evidence(**overrides))
    assert not result.passed
    assert any(message in failure for failure in result.failures)


def test_geographic_clones_fold_into_each_survey_record(tables, shell) -> None:
    """Two production geographic clones train the shell on the frame's own
    rows and weights, so clone 0 draws what the frame draws alone
    (microcosm#931)."""

    person, household, weights = tables
    person_out, receipt = shell
    pool = with_geographic_clones(
        uk_national_frame(
            person=person.assign(person_benunit_id=person["person_household_id"]),
            benunit=pd.DataFrame({"benunit_id": household["household_id"].to_numpy()}),
            household=household,
            household_weights=weights,
            time_period="2024",
        )
    )
    cloned, cloned_receipt = impute_spi_employment_shell(
        pool.table("person"),
        pool.table("household"),
        pool.weights_for("household").values,
        boosted_max_iter=60,
    )
    # Clone 0 keeps every id, so its rows are the frame's own.
    first = cloned["person_id"].isin(person["person_id"])
    columns = list(UK_SPI_EMPLOYMENT_SHELL_REWRITES)
    pd.testing.assert_frame_equal(
        cloned.loc[first].set_index("person_id")[columns],
        person_out.set_index("person_id")[columns],
        check_dtype=False,
    )
    assert cloned_receipt["training"] == receipt["training"]
    assert cloned_receipt["fit"] == receipt["fit"]
    assert (
        cloned_receipt["category_shares"]["training"]
        == receipt["category_shares"]["training"]
    )


def test_the_receipt_counts_source_households_in_clone_zero_at_three_clones(
    tables, shell
) -> None:
    """At K = 3 the receipt counts the FRS adults trained on, the drawn rows
    and the industry copies as at K = 1: in distinct source households, the
    drawn rows among geographic clone 0's, where counts of rows would read
    three times as many (microcosm#931)."""

    person, household, weights = tables
    _, receipt = shell
    pool = with_geographic_clones(
        uk_national_frame(
            person=person.assign(person_benunit_id=person["person_household_id"]),
            benunit=pd.DataFrame({"benunit_id": household["household_id"].to_numpy()}),
            household=household,
            household_weights=weights,
            time_period="2024",
        ),
        n_clones=3,
    )
    _, cloned_receipt = impute_spi_employment_shell(
        pool.table("person"),
        pool.table("household"),
        pool.weights_for("household").values,
        boosted_max_iter=60,
    )
    for key in ("training", "drawn"):
        assert cloned_receipt[key] == receipt[key], key
    for key in ("restricted_draws", "donors_of_another_status_group"):
        assert cloned_receipt["industry_copy"][key] == receipt["industry_copy"][key]
    assert "people" not in receipt["training"]


def test_the_shells_fold_receipt_is_absent_at_one_clone_and_rounded_at_three(
    tables, shell
) -> None:
    """The stage records how its fit's geographic fold met the FRS adults
    only on more than one clone, so a one-clone frame's receipt keeps its
    bytes; the counts are true source households, rounded (microcosm#931)."""

    person, household, weights = tables
    _, receipt = shell
    assert GEOGRAPHIC_FOLD_EVIDENCE not in receipt
    pool = with_geographic_clones(
        uk_national_frame(
            person=person.assign(person_benunit_id=person["person_household_id"]),
            benunit=pd.DataFrame({"benunit_id": household["household_id"].to_numpy()}),
            household=household,
            household_weights=weights,
            time_period="2024",
        ),
        n_clones=3,
    )
    _, cloned = impute_spi_employment_shell(
        pool.table("person"),
        pool.table("household"),
        pool.weights_for("household").values,
        boosted_max_iter=60,
    )
    # The 1,500 FRS adults train the shell, one per household; their clones
    # agree.
    assert cloned[GEOGRAPHIC_FOLD_EVIDENCE] == {
        "clone_count": 3,
        "records": 1500,
        "varied_records": 0,
        "varied_share": 0,
    }


# --- the stage shares the columns it leaves unchanged ------------------------


def _employment_shell_frame():
    person, household, weights = employment_shell_tables(n_frs=300, n_spi=60)
    return with_receipts(
        with_platform_independent_floats(
            uk_national_frame(
                person=person.assign(person_benunit_id=person["person_household_id"]),
                benunit=pd.DataFrame(
                    {"benunit_id": household["household_id"].to_numpy()}
                ),
                household=household,
                household_weights=weights,
                time_period="2024",
            )
        )
    )


def _redraw_employment(frame):
    return UKSPIEmploymentShellStageTransform(stage=_stage(), boosted_max_iter=20)(
        frame
    )


#: The stage, which also runs ``impute_spi_employment_shell``. It rewrites
#: person columns and adds none. It fits a model, so its digest is recorded per
#: machine.
_SHARING_STEPS = {
    "spi_employment_shell.UKSPIEmploymentShellStageTransform.__call__": SharingStep(
        run=_redraw_employment,
        source=_employment_shell_frame,
        digest=on_this_machine(
            "34873e9627dd6e5512f07534822c4544df93dfd78d1cfc04a613266990f7bc70"
        ),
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

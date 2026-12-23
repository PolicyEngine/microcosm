"""ASEC retirement-contribution restoration and PUF-half QRF treatment."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.retirement_contributions as module
from microcosm.build.source_runtime import (
    SourceRuntimeConfig,
    SourceRuntimeContext,
    SourceRuntimeError,
)
from microcosm.build.spec_engine import load_schema_registry
from microcosm.build.us_runtime import scf_auto_loans
from microcosm.build.us_runtime.multispine_pool import (
    run_multispine_post_clone_source_operator,
)
from microcosm.build.us_runtime.puf_support import (
    clone_us_frame_for_puf_support,
    finalize_us_puf_tax_detail_predictions,
)
from microcosm.build.us_runtime.retirement_contributions import (
    US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
    derive_us_retirement_contributions_from_manifest,
    us_retirement_contributions_signal_gate,
    us_retirement_contributions_stage_spec,
    us_retirement_contributions_summary,
    with_us_retirement_contribution_inputs,
)
from microcosm.build.us_runtime.spine_assembly import assemble_spines
from microcosm.fit import QRF
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_release_base_input import asec_frame
from test_support.microcosm_build.us_retirement_contributions import retirement_donor

IRA = "traditional_ira_contributions_desired"
PENSION = "self_employed_pension_contributions_desired"
WORKPLACE = [
    "traditional_401k_contributions_desired",
    "roth_401k_contributions_desired",
]
ROTH_IRA = "roth_ira_contributions_desired"


@pytest.fixture(autouse=True)
def _synthetic_scf(monkeypatch):
    monkeypatch.setattr(module, "load_scf_retirement_donor", retirement_donor)


def _person_source() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_household_id": np.asarray([10, 20, 30, 40], dtype="int64"),
            "person_tax_unit_id": np.asarray([100, 200, 300, 400], dtype="int64"),
            "person_spm_unit_id": np.asarray([1_000, 2_000, 3_000, 4_000]),
            "person_family_id": np.asarray([10_000, 20_000, 30_000, 40_000]),
            "person_marital_unit_id": np.asarray([100_000, 200_000, 300_000, 400_000]),
            # Wage-only, self-employment-only, both, and neither.
            "RETCB_VAL": [1.0, 1.0, 1.0, 1.0],
            "WSAL_VAL": [50_000.0, 0.0, 50_000.0, 0.0],
            "SEMP_VAL": [0.0, 30_000.0, 30_000.0, 0.0],
            "employment_income_before_lsr": [50_000.0, 0.0, 50_000.0, 0.0],
            "self_employment_income_before_lsr": [0.0, 30_000.0, 30_000.0, 0.0],
            "age": [35, 45, 55, 25],
            "is_female": [False, True, False, True],
            "has_esi": [True, False, True, False],
            "tax_unit_role_input": ["HEAD", "HEAD", "HEAD", "HEAD"],
            "social_security_retirement": [0.0, 0.0, 2_000.0, 0.0],
            "social_security_disability": [0.0, 0.0, 0.0, 0.0],
            "social_security_dependents": [0.0, 0.0, 0.0, 0.0],
            "social_security_survivors": [0.0, 0.0, 0.0, 0.0],
        }
    )


def _frame(*, joint: bool = False) -> Frame:
    person = _person_source()
    if joint:
        # The first household files jointly and has one dependent.
        person["tax_unit_role_input"] = ["HEAD", "SPOUSE", "DEPENDENT", "HEAD"]
        for group in US_SCHEMA.group_entities:
            link = US_SCHEMA.membership_column(group)
            end = 1 if group == "marital_unit" else 2
            person.loc[:end, link] = person.loc[0, link]
    tables = {
        entity: pd.DataFrame(
            {f"{entity}_id": person[US_SCHEMA.membership_column(entity)].unique()}
        )
        for entity in US_SCHEMA.group_entities
    }
    tables["person"] = person
    tables["tax_unit"]["filing_status_input"] = (
        ["JOINT", "SINGLE"] if joint else ["SINGLE"] * 4
    )
    weights = np.array([4.0, 10.0]) if joint else np.ones(4)
    return Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})


def _derive(frame: pd.DataFrame) -> pd.DataFrame:
    operation = next(
        operation
        for operation in us_retirement_contributions_stage_spec().operations
        if operation.kind == "derive_retirement_contributions"
    )
    context = SourceRuntimeContext(
        SourceRuntimeConfig(seed=7), {"scf_retirement": retirement_donor()}
    )
    if "person_weight" not in frame:
        frame = frame.assign(person_weight=1.0)
    return derive_us_retirement_contributions_from_manifest(frame, operation, context)


def _stacked_frame() -> Frame:
    direct = with_us_retirement_contribution_inputs(
        _frame(),
        seed=0,
        time_period=2024,
    )
    stacked = clone_us_frame_for_puf_support(direct)
    person = stacked.table("person")
    source_record = np.tile(np.arange(4, dtype=np.int64), 2)
    person["person_spine_source_id"] = source_record
    person["person_support_channel"] = np.where(
        source_record < 3,
        "asec",
        "acs",
    )
    acs = person["person_support_channel"].eq("acs")
    person.loc[acs, ["RETCB_VAL", "WSAL_VAL", "SEMP_VAL"]] = np.nan
    return stacked.replace_tables(person=person)


def test_stage_manifest_pins_sources_operations_and_five_desired_leaves() -> None:
    spec = us_retirement_contributions_stage_spec()

    assert spec.stage == "retirement_contributions"
    assert spec.grain == "person"
    assert tuple(spec.outputs) == US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
    assert [operation.kind for operation in spec.operations] == [
        "read_table",
        "derive_retirement_contributions",
        "impute_retirement_contributions_to_puf_support",
    ]
    assert spec.operations[2].parameters["puf_owned_columns"] == [IRA, PENSION]
    derive = spec.operations[1]
    assert derive.parameters == {
        "age_breaks": [35, 50, 65],
        "donor_table": "scf_retirement",
        "seed_from_build_config": True,
        "roth_dc_share": 0.15,
    }
    (artifact,) = [
        item for item in spec.artifacts if item.get("format") == "stata_in_zip"
    ]
    assert artifact["locator"] == scf_auto_loans.SCF_2022_FULL_EXTRACT_URL
    assert artifact["member"] == scf_auto_loans.SCF_2022_FULL_EXTRACT_MEMBER
    assert artifact["sha256"] == scf_auto_loans.SCF_2022_FULL_EXTRACT_ZIP_SHA256
    assert (
        artifact["member_sha256"] == scf_auto_loans.SCF_2022_FULL_EXTRACT_MEMBER_SHA256
    )


def test_live_draw_and_copy_operations_match_the_closed_schema():
    schema = json.loads(
        files("microcosm.build.spec_engine")
        .joinpath("schema/sources.schema.json")
        .read_text()
    )
    records = schema["$defs"]["source_parameter_record"]["oneOf"]
    stage = us_retirement_contributions_stage_spec()
    for op in stage.operations[1:]:
        (block,) = [
            item
            for item in records
            if item.get("properties", {}).get("kind", {}).get("const") == op.kind
        ]
        keys = {"kind", *op.parameters}
        assert set(block["properties"]) == set(block["required"]) == keys
        assert block["additionalProperties"] is False
    manifest = json.loads(
        files("microcosm.build.us").joinpath("source_stages.json").read_text()
    )
    live = next(row for row in manifest["stages"] if row["stage"] == stage.stage)
    load_schema_registry().validate(live, "sources.schema.json#/$defs/source_stage")


def test_direct_split_scales_one_compatible_contributor_for_each_earnings_type():
    person = _person_source().rename(columns={"age": "A_AGE"})
    person["RETCB_VAL"] = [800, 250, 500, 75]
    result = _derive(person)
    np.testing.assert_allclose(
        result[list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)].to_numpy(),
        [
            [680, 120, 0, 0, 0],
            [0, 0, 150, 0, 100],
            [170, 30, 150, 150, 0],
            [0, 0, 75, 0, 0],
        ],
    )


def test_zero_totals_do_not_fetch_or_allocate(monkeypatch):
    def no_donor(**kwargs):
        pytest.fail("No donor is needed for zero totals.")

    monkeypatch.setattr(module, "load_scf_retirement_donor", no_donor)
    frame = _frame().with_columns("person", RETCB_VAL=0.0)
    result = with_us_retirement_contribution_inputs(frame, seed=7, time_period=2024)
    assert (
        not result.table("person")[list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)]
        .to_numpy()
        .any()
    )


def test_stage_draw_uses_build_seed_and_person_ids_across_row_orders():
    op = us_retirement_contributions_stage_spec().operations[1]
    donor = retirement_donor()
    donor["age"] = 35
    person = _person_source().assign(
        person_weight=1.0, age=35, WSAL_VAL=30_000, SEMP_VAL=0
    )

    def draw(table, seed):
        context = SourceRuntimeContext(
            SourceRuntimeConfig(seed=seed), {"scf_retirement": donor}
        )
        result = derive_us_retirement_contributions_from_manifest(table, op, context)
        return result.set_index("person_id").sort_index()[
            list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)
        ]

    first = draw(person, 7)
    shuffled = person.sample(frac=1, random_state=1).reset_index(drop=True)
    pd.testing.assert_frame_equal(first, draw(shuffled, 7), check_exact=True)
    assert any(not first.equals(draw(person, seed)) for seed in range(4))


def test_direct_split_fails_closed_without_measured_asec_source() -> None:
    with pytest.raises(SourceRuntimeError, match="RETCB_VAL"):
        _derive(_person_source().drop(columns=["RETCB_VAL"]))


@pytest.mark.parametrize(
    ("bad_value", "message"),
    [(np.nan, "nonfinite"), (-1.0, "negative")],
)
def test_direct_split_rejects_invalid_measured_totals(
    bad_value: float,
    message: str,
) -> None:
    person = _person_source()
    person.loc[0, "RETCB_VAL"] = bad_value

    with pytest.raises(SourceRuntimeError, match=message):
        _derive(person)


def test_with_inputs_materializes_signal_and_preserves_reported_total() -> None:
    result = with_us_retirement_contribution_inputs(
        _frame(),
        seed=0,
        time_period=2024,
    )

    gate = us_retirement_contributions_signal_gate(result)
    assert gate.passed, gate.failures
    person = result.table("person")
    allocated = person[list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)].sum(axis=1)
    np.testing.assert_allclose(allocated, person["RETCB_VAL"])
    assert gate.details["survey_joint_participation"] == {
        "ira_only": 2,
        "workplace_only": 1,
        "both": 1,
    }
    audit = gate.details["survey_draw"]
    assert audit["donor"]["excluded_person_implicates"] == 2
    assert audit["donor"]["ira_contribution_year"] == 2021
    assert audit["seed"] == 0
    assert audit["fallback_cells"] == 1
    assert gate.details["workplace_share_among_ira_contributors"] == {
        "traditional_ira": {
            "survey": pytest.approx(1 / 3),
            "copies": None,
            "other": None,
        },
        "roth_ira": {"survey": 1.0, "copies": None, "other": None},
    }
    assert gate.details["copy_training"] is None


def test_stacked_gate_validates_physical_source_and_reconciles_direct_role() -> None:
    stacked = _stacked_frame()

    gate = us_retirement_contributions_signal_gate(stacked)

    assert gate.passed, gate.failures
    assert gate.details["source_rows"] == 6
    assert gate.details["source_reconciliation_rows"] == 3
    assert gate.details["allocation_mismatch_rows"] == 0

    person = stacked.table("person")
    asec_puf_role = person["person_support_channel"].eq("asec") & person[
        "person_support_clone_index"
    ].eq(1)
    person.loc[person.index[asec_puf_role][0], "RETCB_VAL"] = np.nan
    stacked = stacked.replace_tables(person=person)
    with pytest.raises(SourceRuntimeError, match="RETCB_VAL"):
        us_retirement_contributions_summary(stacked)


def test_retirement_forest_sees_signed_net_business_income(qrf):
    frame = _tax_draw().with_columns(
        "person",
        self_employment_income_before_lsr=[200, -300, 0, 40] * 2,
        sstb_self_employment_income_before_lsr=[-500, 1_000, 80, 0] * 2,
    )
    with_us_retirement_contribution_inputs(frame, seed=7, time_period=2024)
    for rows in (qrf["training"], qrf["test"]):
        np.testing.assert_array_equal(
            rows["self_employment_income"], [-300, 700, 80, 40]
        )


def test_retirement_predictor_accepts_main_alone_or_the_survey_total():
    main = "self_employment_income_before_lsr"
    frame = _frame().with_columns("person", **{main: [200, -300, 0, 40]})
    predictors = module._person_retirement_predictors(frame)
    np.testing.assert_array_equal(
        predictors["self_employment_income"], frame.person[main]
    )
    survey = frame.replace_tables(person=frame.person.drop(columns=main))
    # The survey total covers the whole business, so a service amount adds nothing.
    service = {"sstb_self_employment_income_before_lsr": [5, 5, 5, 5]}
    for people in (survey, survey.with_columns("person", **service)):
        predictors = module._person_retirement_predictors(people)
        np.testing.assert_array_equal(
            predictors["self_employment_income"], survey.person["SEMP_VAL"]
        )


def test_a_loss_supplies_no_self_employed_pension_earnings() -> None:
    pension = "self_employed_pension_contributions_desired"
    predictions = pd.DataFrame({pension: [9.0, 8.0, 7.0]})
    result = module.postprocess_us_retirement_contribution_predictions(
        predictions,
        employment_income=np.array([100, 0, 0]),
        self_employment_income=np.array([-50, 0, 20]),
    )
    assert result[pension].tolist() == [0, 0, 7]


def test_overlap_keeps_people_without_survey_totals_apart():
    # The fourth person comes from the ACS and holds only an IRA.
    summary = us_retirement_contributions_summary(_stacked_frame())
    assert summary["workplace_share_among_ira_contributors"] == {
        "traditional_ira": {
            "survey": 0.5,
            "copies": pytest.approx(1 / 3),
            "other": 0.0,
        },
        "roth_ira": {"survey": 1.0, "copies": 1.0, "other": None},
    }


def test_overlap_keeps_acs_people_apart_without_the_survey_total():
    stacked = _stacked_frame()
    person = stacked.table("person").drop(columns="RETCB_VAL")
    with_total = us_retirement_contributions_summary(stacked)
    without = us_retirement_contributions_summary(stacked.replace_tables(person=person))
    for key in ("workplace_share_among_ira_contributors", "survey_joint_participation"):
        assert without[key] == with_total[key]


def test_a_draw_without_copies_drops_the_earlier_receipts(qrf):
    result = with_us_retirement_contribution_inputs(
        _tax_draw(joint=True), seed=7, time_period=2024
    )
    assert us_retirement_contributions_summary(result)["copy_training"]["rows"] == 4
    survey = result.table("person")["person_support_clone_index"].eq(0)
    again = with_us_retirement_contribution_inputs(
        result.select(survey.to_numpy()), seed=7, time_period=2024
    )
    summary = us_retirement_contributions_summary(again)
    assert summary["copy_training"] is None
    assert summary["workplace_removals"] is None
    assert summary["survey_draw"] is not None


def test_training_receipt_counts_the_sample_that_the_forest_gets(qrf, monkeypatch):
    spec = module.us_retirement_contributions_stage_spec()
    operations = tuple(
        replace(operation, parameters={**operation.parameters, "max_train_samples": 2})
        if "max_train_samples" in operation.parameters
        else operation
        for operation in spec.operations
    )
    monkeypatch.setattr(
        module,
        "us_retirement_contributions_stage_spec",
        lambda: replace(spec, operations=operations),
    )
    result = with_us_retirement_contribution_inputs(
        _tax_draw(joint=True), seed=7, time_period=2024
    )
    receipt = us_retirement_contributions_summary(result)["copy_training"]
    assert len(qrf["training"]) == receipt["rows"] == 2
    assert receipt["rows_with_account"] == {
        column: int((qrf["training"][column] > 0).sum())
        for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
    }


def test_loader_reads_the_named_survey_file(monkeypatch):
    seen = {}

    def load(**options):
        seen.update(options)
        return retirement_donor()

    monkeypatch.setattr(module, "load_scf_retirement_donor", load)
    with_us_retirement_contribution_inputs(
        _frame(), seed=7, time_period=2024, scf_full_extract="p22i6.dta"
    )
    assert seen == {"roth_dc_share": 0.15, "full_extract": "p22i6.dta"}


def _tax_draw(*, joint: bool = False) -> Frame:
    direct = with_us_retirement_contribution_inputs(
        _frame(joint=joint), seed=7, time_period=2024
    )
    expanded = clone_us_frame_for_puf_support(direct)
    person = expanded.table("person")
    copies = person["person_support_clone_index"].gt(0)
    person.loc[copies, IRA] = [0.0, 50.25, 0.0, -0.0]
    person.loc[copies, PENSION] = [20.5, 22.0, -0.0, 0.0]
    return expanded.replace_tables(person=person)


def test_imputation_waits_for_copies_and_refuses_unknown_ownership() -> None:
    operation = us_retirement_contributions_stage_spec().operations[2]
    impute = module.impute_us_retirement_contributions_to_puf_support_from_manifest
    person = _person_source()
    pd.testing.assert_frame_equal(impute(person, operation, None), person)
    parameters = dict(operation.parameters)
    del parameters["puf_owned_columns"]
    for invalid, message in (
        (parameters, "puf_owned_columns"),
        ({**parameters, "puf_owned_columns": [IRA, ROTH_IRA]}, "puf_owned_columns"),
        ({**operation.parameters, "unknown": []}, "unknown"),
    ):
        bad = replace(operation, parameters=invalid)
        with pytest.raises(SourceRuntimeError, match=message):
            impute(person, bad, None)


@pytest.mark.parametrize("column", [IRA, PENSION])
@pytest.mark.parametrize("bad", ["absent", np.nan, np.inf, -1.0, "all zero"])
def test_invalid_tax_draw_stops_before_prediction(column, bad, monkeypatch) -> None:
    frame = _tax_draw()
    person = frame.table("person")
    copies = person["person_support_clone_index"].gt(0)
    if bad == "absent":
        person = person.drop(columns=column)
    elif bad == "all zero":
        person.loc[copies, column] = 0.0
    else:
        person.loc[person.index[copies][-1], column] = bad
    monkeypatch.setattr(module, "QRF", lambda **kwargs: pytest.fail("fit started"))
    with pytest.raises(SourceRuntimeError, match=column):
        with_us_retirement_contribution_inputs(
            frame.replace_tables(person=person), seed=7, time_period=2024
        )


@pytest.fixture
def qrf(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {}

    class FakeFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            calls["test"] = test.copy()
            return pd.DataFrame(
                {
                    column: np.full(len(test), index + 1.0)
                    for index, column in enumerate(
                        US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
                    )
                },
                index=test.index,
            )

    class FakeQRF:
        def __init__(self, **kwargs: object) -> None:
            calls["init"] = kwargs

        def fit(
            self,
            training: pd.DataFrame,
            predictors: list[str],
            targets: list[str],
            *,
            weights: np.ndarray,
        ) -> FakeFitted:
            calls["training"] = training.copy()
            calls["predictors"] = predictors
            calls["targets"] = targets
            calls["weights"] = weights.copy()
            return FakeFitted()

    monkeypatch.setattr(module, "QRF", FakeQRF)
    return calls


def test_tax_draw_uses_earnings_in_both_stage_orders(qrf) -> None:
    source = _frame(joint=True).with_columns(
        "person",
        age=[45, 45, 55, 25],
        RETCB_VAL=[100.0, 0.0, 50.0, 0.0],
        WSAL_VAL=[30_000.0, 30_000.0, 50_000.0, 0.0],
        SEMP_VAL=[10_000.0, 10_000.0, 30_000.0, 0.0],
        employment_income_before_lsr=[30_000.0, 30_000.0, 50_000.0, 0.0],
        self_employment_income_before_lsr=[10_000.0, 10_000.0, 30_000.0, 0.0],
    )
    survey = with_us_retirement_contribution_inputs(source, seed=7, time_period=2024)
    assert (survey.table("person").loc[0, [IRA, PENSION]] > 0).all()
    assert (survey.table("person").loc[1, [IRA, PENSION]] == 0).all()

    def place(frame: Frame) -> pd.DataFrame:
        expanded = clone_us_frame_for_puf_support(frame)
        units = expanded.table("tax_unit")
        draws = pd.DataFrame(
            {IRA: [10_000.0, 500.0], PENSION: [2_000.0, 100.0]},
            index=units.index[units["tax_unit_support_clone_index"].eq(1)],
        )
        placed = finalize_us_puf_tax_detail_predictions(
            expanded,
            draws.assign(weight=[2.0, 5.0]),
            draws,
            person_outputs=(IRA, PENSION),
            tax_unit_outputs=(),
            tail_bound_diagnostics=[],
        )
        person = with_us_retirement_contribution_inputs(
            placed, seed=7, time_period=2024
        ).table("person")
        return person.loc[person["person_support_clone_index"].gt(0), [IRA, PENSION]]

    base = place(survey)
    pool = place(source)
    # Both filers earn the same. The dependent earns more but takes no
    # share. The single filer has no earnings and gets the fallback.
    np.testing.assert_array_equal(
        base.to_numpy(), [[5_000, 1_000], [5_000, 1_000], [0, 0], [500, 100]]
    )
    pd.testing.assert_frame_equal(base, pool, check_exact=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_copies_keep_deduction_bytes_and_survey_keeps_its_split(qrf, dtype) -> None:
    frame = _tax_draw()
    before = frame.table("person").astype({IRA: dtype, PENSION: dtype})
    frame = frame.replace_tables(person=before)
    result = with_us_retirement_contribution_inputs(frame, seed=7, time_period=2024)
    assert qrf["init"] == {"n_estimators": 100, "seed": 7}
    assert len(qrf["training"]) == len(qrf["test"]) == 4
    assert qrf["targets"] == list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)

    after = result.table("person")
    copies = before["person_support_clone_index"].gt(0)
    pd.testing.assert_frame_equal(
        after.loc[~copies], before.loc[~copies], check_exact=True
    )
    for column in (IRA, PENSION):
        original = before.loc[copies, column].to_numpy()
        kept = after.loc[copies, column].to_numpy()
        assert kept.dtype == original.dtype
        assert kept.tobytes() == original.tobytes()
    # The first copy has a pension despite zero Schedule C income. Only
    # the two wage earners without an IRA deduction keep workplace draws.
    assert after.loc[copies, PENSION].iloc[0] == 20.5
    np.testing.assert_array_equal(
        after.loc[copies, [*WORKPLACE, ROTH_IRA]].to_numpy(),
        [[1, 2, 4], [0, 0, 0], [1, 2, 4], [0, 0, 4]],
    )
    assert us_retirement_contributions_summary(result)["workplace_removals"] == {
        "people": 0,
        "weighted_dollars": 0.0,
        "roth_ira_returns": 1,
        "roth_ira_weighted_dollars": 4 / 2,
    }


@pytest.mark.parametrize(
    ("deductions", "roth"),
    [([50, 0], [0, 4]), ([0, 50], [4, 0]), ([25, 25], [0, 0])],
)
def test_ira_clears_both_filers_workplace_draws_and_only_the_holders_roth(
    qrf, deductions, roth
) -> None:
    frame = _tax_draw(joint=True)
    person = frame.table("person")
    copies = person["person_support_clone_index"].gt(0)
    person.loc[copies, "employment_income_before_lsr"] = 1.0
    person.loc[copies, IRA] = [*deductions, 0.0, 0.0]
    person.loc[copies, PENSION] = [30.0, 20.0, 0.0, 1.0]
    result = with_us_retirement_contribution_inputs(
        frame.replace_tables(person=person), seed=7, time_period=2024
    )
    after = result.table("person")
    np.testing.assert_array_equal(
        after.loc[copies, [*WORKPLACE, ROTH_IRA]].to_numpy(),
        [[0, 0, roth[0]], [0, 0, roth[1]], [1, 2, 4], [1, 2, 4]],
    )
    pd.testing.assert_frame_equal(
        after.loc[copies, [IRA, PENSION]],
        person.loc[copies, [IRA, PENSION]],
        check_exact=True,
    )
    # Each copy has half the original weight. Each filer loses both plans.
    assert us_retirement_contributions_signal_gate(result).details[
        "workplace_removals"
    ] == {
        "people": 2,
        "weighted_dollars": 2 * (1 + 2) * (4 / 2),
        "roth_ira_returns": 1,
        "roth_ira_weighted_dollars": (8 - sum(roth)) * (4 / 2),
    }


@pytest.mark.parametrize("column", [IRA, PENSION])
@pytest.mark.parametrize("change", ["amount", "signed zero", "dtype"])
def test_stage_refuses_changes_to_copied_deductions(qrf, monkeypatch, column, change):
    frame = _tax_draw()
    run = module.run_source_stage

    def changed_stage(*args, **kwargs):
        output = run(*args, **kwargs)
        if change == "dtype":
            output[column] = output[column].astype(np.float32)
        elif change == "signed zero":
            # The third copy holds positive zero for IRA and negative zero for pension.
            output.iloc[6, output.columns.get_loc(column)] *= -1
        else:
            output.iloc[5, output.columns.get_loc(column)] += 1
        return output

    monkeypatch.setattr(module, "run_source_stage", changed_stage)
    with pytest.raises(SourceRuntimeError, match=f"{column}.*changed on copies"):
        with_us_retirement_contribution_inputs(frame, seed=7, time_period=2024)


@pytest.mark.parametrize("column", [IRA, PENSION])
def test_copied_dependent_requires_rebuilding_the_base(monkeypatch, column):
    frame = _tax_draw(joint=True)
    person = frame.table("person")
    person.loc[6, column] = 1.0
    monkeypatch.setattr(
        module, "run_source_stage", lambda *a, **kw: pytest.fail("stage started")
    )
    with pytest.raises(
        SourceRuntimeError, match=f"copied dependent.*{column}.*built before.*rebuilt"
    ):
        with_us_retirement_contribution_inputs(
            frame.replace_tables(person=person), seed=7, time_period=2024
        )


def test_real_five_target_fit_keeps_survey_and_three_draws() -> None:
    source = asec_frame(n=64)
    expanded = clone_us_frame_for_puf_support(source)
    person = expanded.table("person")
    copies = person["person_support_clone_index"].gt(0)
    person[IRA] = 0.0
    person[PENSION] = 0.0
    person.loc[person.index[copies][0], [IRA, PENSION]] = [500.0, 200.0]
    frame = expanded.replace_tables(person=person)

    # Refit the same chain on the joint survey amounts. Roth uses the drawn IRA.
    targets = [*WORKPLACE, IRA, ROTH_IRA, PENSION]
    survey = _derive(
        source.table("person").assign(
            person_weight=frame.resolve_weights("person").values[~copies]
        )
    )[targets]
    predictors = module._person_retirement_predictors(frame)
    training = predictors.loc[~copies].join(survey)
    fitted = QRF(n_estimators=100, seed=7).fit(
        training,
        list(predictors),
        targets,
        weights=frame.resolve_weights("person").values[~copies],
    )
    test = predictors.loc[copies]
    previous = module.postprocess_us_retirement_contribution_predictions(
        fitted.predict(test),
        employment_income=test["employment_income"].to_numpy(),
        self_employment_income=test["self_employment_income"].to_numpy(),
    )
    after = with_us_retirement_contribution_inputs(
        frame, seed=7, time_period=2024
    ).table("person")
    pd.testing.assert_frame_equal(after.loc[~copies, targets], survey, check_exact=True)
    # Each unit has one member. Only the first copy has a kept IRA.
    used = [*WORKPLACE, ROTH_IRA]
    expected = previous[used].copy()
    expected.iloc[0] = 0.0
    assert (expected > 0).any().all()
    pd.testing.assert_frame_equal(after.loc[copies, used], expected, check_exact=True)


def test_acs_transfer_clears_only_new_draws() -> None:
    import microcosm.build.us_runtime.stacked_spine as stacked
    from test_support.microcosm_build.us_stacked_spine import (
        _post_puf_transfer_fixture,
        _with_tax_unit_roles,
    )

    frame = _with_tax_unit_roles(_post_puf_transfer_fixture())
    person = frame.table("person")
    acs = person["person_support_channel"].eq("acs")
    native = acs & person["person_support_clone_index"].eq(0)
    pair = native & person["person_tax_unit_id"].duplicated(keep=False)
    head, spouse = person.index[pair]
    single = person.index[native & ~pair][0]
    # Each donor gives the same draw. The spouse has a stored workplace
    # contribution. A separate filer has a stored Roth IRA.
    columns = [IRA, PENSION, *WORKPLACE, ROTH_IRA]
    for column, value in zip(columns, [50, 20, 1, 2, 4], strict=True):
        person[column] = float(value)
    person.loc[[head, single], IRA] = np.nan
    person.loc[spouse, IRA] = 0.0
    person.loc[[head, spouse, single], WORKPLACE] = np.nan
    person.loc[spouse, WORKPLACE[0]] = 12.0
    person.loc[[head, spouse], ROTH_IRA] = np.nan
    person.loc[single, ROTH_IRA] = 16.0
    # A copy's IRA deduction comes from its tax record. One copy has none.
    copies = acs & ~native
    person.loc[copies, [*WORKPLACE, ROTH_IRA]] = np.nan
    without = person.index[
        copies & ~person["person_tax_unit_id"].duplicated(keep=False)
    ][0]
    person.loc[without, IRA] = 0.0
    frame = frame.replace_tables(person=person)
    surface = {
        "person": {
            "puf_tax_itemization": (IRA, PENSION),
            "source_operator_retirement_contributions": (*WORKPLACE, ROTH_IRA),
        }
    }
    authority = stacked._make_test_stacked_authority(
        declared_surface=surface, gap_fill_plan=(), post_puf_transfer_surface=surface
    )
    result = stacked._transfer_stacked_post_puf_inputs_with_test_authority(
        frame, authority=authority, seed=7, n_estimators=4
    )
    after = result.frame.table("person")
    expected = person[columns].fillna(
        {IRA: 50.0, WORKPLACE[0]: 1.0, WORKPLACE[1]: 2.0, ROTH_IRA: 4.0}
    )
    holding = person.index[copies & person[IRA].gt(0)]
    assert person.loc[holding, "tax_unit_role_input"].isin(["HEAD", "SPOUSE"]).all()
    expected.loc[holding, [*WORKPLACE, ROTH_IRA]] = 0.0
    expected.loc[[head, spouse, single], [*WORKPLACE, ROTH_IRA]] = [
        [0, 0, 0],
        [12, 0, 4],
        [0, 0, 16],
    ]
    pd.testing.assert_frame_equal(after[columns], expected, check_exact=True)
    weights = pd.Series(frame.resolve_weights("person").values, index=person.index)
    assert result.receipt["acs_retirement_removals"] == {
        "people": 3 + len(holding),
        "weighted_dollars": pytest.approx(
            5 * weights[head] + 3 * weights[single] + 3 * weights[holding].sum()
        ),
        "roth_ira_returns": 1 + person.loc[holding, "person_tax_unit_id"].nunique(),
        "roth_ira_weighted_dollars": pytest.approx(
            4 * weights[head] + 4 * weights[holding].sum()
        ),
    }


def test_later_copies_keep_the_primary_tax_draw(qrf) -> None:
    frame = _tax_draw()
    person = frame.table("person")
    person["person_spine_source_id"] = person["person_source_id"]
    person["person_support_channel"] = "asec"
    person.loc[[6, 7], "person_support_clone_index"] = [2, 3]
    for column in ("person_source_id", "person_spine_source_id", IRA, PENSION):
        person.loc[[6, 7], column] = person.loc[5, column]
    result = with_us_retirement_contribution_inputs(
        frame.replace_tables(person=person), seed=7, time_period=2024
    ).table("person")
    for column in (IRA, PENSION):
        assert result.loc[[5, 6, 7], column].to_numpy().tobytes() == (
            person.loc[[5], column].to_numpy().tobytes() * 3
        )
    assert (result.loc[[6, 7], WORKPLACE] == 0).all().all()


def test_signal_gate_rejects_a_default_leaf() -> None:
    result = with_us_retirement_contribution_inputs(
        _frame(),
        seed=0,
        time_period=2024,
    )
    result = result.with_columns("person", roth_ira_contributions_desired=0.0)

    gate = us_retirement_contributions_signal_gate(result)

    assert not gate.passed
    assert any("roth_ira_contributions_desired" in failure for failure in gate.failures)


def test_only_survey_rows_enter_draw_and_every_copy_cell_survives_derivation():
    person = _tax_draw().table("person")
    copies = person["person_support_clone_index"].gt(0)
    person.loc[copies, ["RETCB_VAL", "WSAL_VAL", "SEMP_VAL"]] = np.nan
    for i, column in enumerate([*WORKPLACE, ROTH_IRA]):
        person.loc[copies, column] = [0.0, -0.0, i + 1.25, i + 3.5]
    result = _derive(person)
    audit = result.attrs[module.US_RETIREMENT_SURVEY_DRAW_ATTR]
    assert sum(cell["recipient_rows"] for cell in audit["cells"]) == 4
    for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS:
        assert result[column].dtype == person[column].dtype
        assert result.loc[copies, column].to_numpy().tobytes() == (
            person.loc[copies, column].to_numpy().tobytes()
        )


def _pool_half(first_id: int, *, survey: bool) -> Frame:
    person = _person_source()
    frame = _frame()
    tables = {entity: frame.table(entity) for entity in frame.entities}
    person["PERIDNUM"] = pd.array(list("ABCD"), dtype="string")
    if not survey:
        person[["RETCB_VAL", "WSAL_VAL", "SEMP_VAL"]] = np.nan
        person["PERIDNUM"] = pd.array([pd.NA] * 4, dtype="string")
    tables["person"] = person
    for table in tables.values():
        for column in table.columns[table.columns.str.endswith("_id")]:
            table[column] += first_id
    return Frame(tables, US_SCHEMA, {"household": frame.weights_for("household")})


def test_pool_receipt_carries_the_survey_draw(qrf):
    pool = assemble_spines(
        {"asec": _pool_half(0, survey=True), "acs": _pool_half(10**6, survey=False)},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    pool = clone_us_frame_for_puf_support(pool)
    person = pool.table("person")
    copies = person["person_support_clone_index"].gt(0)
    for column in (IRA, PENSION):
        person[column] = np.where(copies, 50.0, np.nan)
    result = run_multispine_post_clone_source_operator(
        pool.replace_tables(person=person), "with_us_retirement_contribution_inputs"
    )
    (operator,) = result.receipt["suboperators"]
    receipt = operator["kernel_receipt"]
    assert receipt["survey_draw"]["donor"]["excluded_person_implicates_by_rule"]
    assert set(receipt["survey_joint_participation"]) == {
        "ira_only",
        "workplace_only",
        "both",
    }
    assert min(receipt["survey_joint_participation"].values()) > 0
    overlap = receipt["workplace_share_among_ira_contributors"]
    assert overlap["traditional_ira"]["survey"] == pytest.approx(1 / 3)
    # Every copy draws an IRA deduction, and the draw clears its workplace plans.
    assert overlap["traditional_ira"]["copies"] == 0.0
    assert receipt["copy_training"]["rows"] == 4
    assert receipt["copy_training"]["rows_with_account"][ROTH_IRA] == 1
    json.dumps(receipt)


def test_overlap_uses_person_weights_within_each_half_and_only_workplace_plans(qrf):
    frame = _tax_draw(joint=True)
    result = with_us_retirement_contribution_inputs(frame, seed=7, time_period=2024)
    summary = us_retirement_contributions_summary(result)
    # Three survey holders have weights 2, 2 and 5. The first has only a
    # pension beside the IRA. The second has both employee plans.
    assert summary["workplace_share_among_ira_contributors"]["traditional_ira"] == {
        "survey": pytest.approx(2 / 9),
        "copies": 0.0,
        "other": None,
    }
    # The forest learned from the four survey people.
    training = qrf["training"]
    assert summary["copy_training"] == {
        "rows": 4,
        "rows_with_account": {
            column: int((training[column] > 0).sum())
            for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
        },
    }
    assert summary["copy_training"]["rows_with_account"][ROTH_IRA] == 1
    assert summary["source_reconciliation_rows"] == 4
    assert summary["allocation_mismatch_rows"] == 0
    assert summary["survey_draw"]["donor"]["excluded_person_implicates"] == 2
    np.testing.assert_array_equal(
        qrf["training"][list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)].to_numpy(),
        result.table("person")
        .loc[:3, list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS)]
        .to_numpy(),
    )
    # A malformed copy with a Roth workplace plan must show up in the receipt.
    person = result.table("person")
    person.loc[5, WORKPLACE[1]] = 1.0
    person.loc[7, IRA] = 1.0
    # The survey holder with weight 5 now has only a Roth IRA. This
    # changes the denominator for traditional IRAs alone.
    person.loc[3, [IRA, ROTH_IRA]] = [0.0, 1.0]
    changed = us_retirement_contributions_summary(result.replace_tables(person=person))
    assert changed["workplace_share_among_ira_contributors"]["traditional_ira"] == {
        "survey": pytest.approx(1 / 2),
        "copies": pytest.approx(2 / 7),
        "other": None,
    }
    assert changed["workplace_share_among_ira_contributors"]["roth_ira"] == {
        "survey": pytest.approx(2 / 7),
        # The spouse's IRA cleared their own Roth IRA. Of the three left, with
        # weights 2, 2 and 5, only the working dependent has a workplace plan.
        "copies": pytest.approx(2 / 9),
        "other": None,
    }
    assert changed["survey_joint_participation"]["ira_only"] == 7


@pytest.mark.parametrize("group", ["ira_only", "workplace_only", "both"])
def test_survey_gate_needs_each_joint_group_even_if_copies_supply_it(group):
    frame = _tax_draw()
    person = frame.table("person")
    if group == "ira_only":
        person.loc[[1, 3], WORKPLACE[0]] = 0.25
        person.loc[[1, 3], IRA] -= 0.25
    elif group == "workplace_only":
        person.loc[0, WORKPLACE[0]] -= 0.25
        person.loc[0, ROTH_IRA] += 0.25
    else:
        person.loc[2, ROTH_IRA] += person.loc[2, WORKPLACE].sum()
        person.loc[2, WORKPLACE] = 0.0
    gate = us_retirement_contributions_signal_gate(frame.replace_tables(person=person))
    assert not gate.passed
    (failure,) = [failure for failure in gate.failures if group in failure]
    assert failure.endswith("must be rebuilt.")
    assert gate.details["allocation_mismatch_rows"] == 0


@pytest.mark.parametrize("reported", [0.0, 2.0])
def test_survey_gate_rejects_changed_totals_including_zero(reported):
    result = with_us_retirement_contribution_inputs(_frame(), seed=7, time_period=2024)
    person = result.table("person")
    person.loc[0, "RETCB_VAL"] = reported
    gate = us_retirement_contributions_signal_gate(result.replace_tables(person=person))
    assert not gate.passed
    assert gate.details["allocation_mismatch_rows"] == 1
    assert any("RETCB_VAL" in failure for failure in gate.failures)


def test_zero_weight_survey_group_does_not_supply_signal():
    frame = _frame()
    frame = Frame(
        {entity: frame.table(entity) for entity in frame.entities},
        US_SCHEMA,
        {"household": Weights(np.array([1.0, 1.0, 0.0, 1.0]), WeightKind.DESIGN)},
    )
    result = with_us_retirement_contribution_inputs(frame, seed=7, time_period=2024)
    gate = us_retirement_contributions_signal_gate(result)
    assert not gate.passed
    assert any("both" in failure for failure in gate.failures)
    assert gate.details["survey_joint_participation"]["both"] == 0

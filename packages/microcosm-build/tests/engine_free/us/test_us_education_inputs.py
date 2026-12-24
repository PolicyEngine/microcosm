"""Check both credit fact sets, assistance and the survey transfer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.stochastic_assignment import keyed_tie_order
from microcosm.build.us_runtime import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS,
    US_EDUCATION_INPUTS_NONCONSTANT_PERSON_COLUMNS,
    US_EDUCATION_INPUTS_OUTPUT_COLUMNS,
    US_EDUCATION_INPUTS_REQUIRED_SOURCE_COLUMNS,
    US_EDUCATION_INPUTS_STAGE_NAME,
    clone_us_frame_for_puf_support,
    derive_us_education_inputs_from_manifest,
    impute_us_puf_tax_detail_support,
    support_channel_column,
    us_education_inputs_signal_gate,
    us_education_inputs_stage_spec,
    us_education_inputs_summary,
    with_us_education_inputs,
)
from microcosm.build.us_runtime.education_inputs import (
    US_EDUCATION_INPUTS_OWNED_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.education_tuition import (
    AOTC_TOTAL,
    EDUCATION_TOTALS,
    LLC_TOTAL,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE,
    _credit_draw_ratios,
    _sparsify_tax_unit_output_to_donor_positive_rate,
    finalize_us_puf_tax_detail_predictions,
)
from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers
from microcosm.build.us_runtime.support_provenance import (
    spine_source_id_column,
    support_source_id_column,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

TIME_PERIOD = 2024

_EXPECTED_AOTC_COLUMNS = (
    "is_pursuing_credential_for_american_opportunity_credit",
    "attends_eligible_educational_institution_for_american_opportunity_credit",
    "is_enrolled_at_least_half_time_for_american_opportunity_credit",
    "has_american_opportunity_credit_1098_t_or_exception",
    "has_american_opportunity_credit_institution_ein",
)
_EXPECTED_LLC_COLUMNS = (
    "has_lifetime_learning_credit_1098_t_or_exception",
    "attends_eligible_educational_institution_for_lifetime_learning_credit",
)
_EXPECTED_OUTPUT_COLUMNS = (
    "qualified_tuition_expenses",
    "educational_assistance",
    *_EXPECTED_AOTC_COLUMNS,
    *_EXPECTED_LLC_COLUMNS,
)
_EXPECTED_OWNED_OUTPUT_COLUMNS = (
    "educational_assistance",
    *_EXPECTED_AOTC_COLUMNS,
    *_EXPECTED_LLC_COLUMNS,
)


def _person_table(rows: list[dict]) -> pd.DataFrame:
    """Return a person table with both education source columns present."""

    records: list[dict] = []
    for index, row in enumerate(rows):
        record = {
            "is_full_time_college_student": True,
            "ED_VAL": 0.0,
            "qualified_tuition_expenses": 0.0,
        }
        record.update(row)
        record.setdefault("person_id", index + 1)
        record.setdefault("person_household_id", index + 1)
        records.append(record)
    return pd.DataFrame(records)


def _us_frame(
    person_rows: list[dict],
    *,
    household_weights: list[float] | None = None,
) -> Frame:
    person = _person_table(person_rows)
    n = len(person)
    household_ids = person["person_household_id"].to_numpy(dtype=np.int64)
    unique_households = np.unique(household_ids)
    person["person_tax_unit_id"] = household_ids + 1_000
    person["person_spm_unit_id"] = household_ids + 2_000
    person["person_family_id"] = household_ids + 3_000
    person["person_marital_unit_id"] = np.arange(n, dtype=np.int64) + 4_000
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": unique_households}),
        "tax_unit": pd.DataFrame(
            {"tax_unit_id": unique_households + 1_000, "filing_status_input": "SINGLE"}
        ),
        "spm_unit": pd.DataFrame({"spm_unit_id": unique_households + 2_000}),
        "family": pd.DataFrame({"family_id": unique_households + 3_000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.arange(n, dtype=np.int64) + 4_000}
        ),
    }
    weights = (
        [1.0] * len(unique_households)
        if household_weights is None
        else household_weights
    )
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                values=np.asarray(weights, dtype=np.float64),
                kind=WeightKind.DESIGN,
            )
        },
    )


def _plausible_rows() -> list[dict]:
    """100 people: 2% with tuition and 4% with assistance."""

    rows = [
        {"qualified_tuition_expenses": 1_000.0},
        {"qualified_tuition_expenses": 4_000.0},
        {"ED_VAL": 2_500.0},
        {"ED_VAL": 5_000.0},
        {"ED_VAL": 7_500.0},
        {"ED_VAL": 10_000.0},
    ]
    rows.extend({} for _ in range(94))
    return rows


def _operation():
    spec = us_education_inputs_stage_spec()
    return next(op for op in spec.operations if op.kind == "derive_education_inputs")


class TestManifestDeclaration:
    def test_stage_declares_the_complete_nine_column_family(self) -> None:
        spec = us_education_inputs_stage_spec()

        assert spec.stage == US_EDUCATION_INPUTS_STAGE_NAME == "education_inputs"
        assert US_AOTC_ELIGIBILITY_OUTPUT_COLUMNS == _EXPECTED_AOTC_COLUMNS
        assert US_EDUCATION_INPUTS_OUTPUT_COLUMNS == _EXPECTED_OUTPUT_COLUMNS
        assert (
            US_EDUCATION_INPUTS_OWNED_OUTPUT_COLUMNS == _EXPECTED_OWNED_OUTPUT_COLUMNS
        )
        assert (
            US_EDUCATION_INPUTS_NONCONSTANT_PERSON_COLUMNS == _EXPECTED_OUTPUT_COLUMNS
        )
        assert tuple(spec.outputs) == _EXPECTED_OUTPUT_COLUMNS
        assert US_EDUCATION_INPUTS_REQUIRED_SOURCE_COLUMNS == (
            "ED_VAL",
            "qualified_tuition_expenses",
        )
        assert set(spec.nonnegative_outputs) == {
            "qualified_tuition_expenses",
            "educational_assistance",
        }

    def test_stage_reads_person_then_derives_education_inputs(self) -> None:
        kinds = [
            operation.kind for operation in us_education_inputs_stage_spec().operations
        ]
        assert kinds == ["read_table", "derive_education_inputs"]

    def test_handler_is_registered(self) -> None:
        handlers = us_source_operation_handlers()
        assert (
            handlers["derive_education_inputs"]
            is derive_us_education_inputs_from_manifest
        )


class TestDerivation:
    def _derive(self, table: pd.DataFrame) -> pd.DataFrame:
        return derive_us_education_inputs_from_manifest(table, _operation(), None)

    def test_preserves_upstream_tuition_and_flags_exactly_positive_tuition(
        self,
    ) -> None:
        # The survey transfer has only person tuition.
        table = _person_table(
            [
                {"qualified_tuition_expenses": 0.0},
                {"qualified_tuition_expenses": 1_250.0},
                {"qualified_tuition_expenses": 4_000.0},
            ]
        )

        result = self._derive(table)

        assert result["qualified_tuition_expenses"].tolist() == [0.0, 1_250.0, 4_000.0]
        expected = [False, True, True]
        for column in _EXPECTED_AOTC_COLUMNS:
            assert result[column].tolist() == expected

    def test_preserves_upstream_tuition_bytes_and_dtype(self) -> None:
        tuition = np.asarray([0.0, 1_250.25, 4_000.5], dtype=np.float32)
        table = pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "ED_VAL": [0.0, 0.0, 0.0],
                "qualified_tuition_expenses": tuition,
            }
        )
        expected_bytes = table["qualified_tuition_expenses"].to_numpy().tobytes()

        result = self._derive(table)

        assert result["qualified_tuition_expenses"].dtype == np.dtype("float32")
        assert (
            result["qualified_tuition_expenses"].to_numpy().tobytes() == expected_bytes
        )

    def test_maps_ed_val_to_educational_assistance(self) -> None:
        result = self._derive(_person_table([{"ED_VAL": 750.0}, {"ED_VAL": 0.0}]))
        assert result["educational_assistance"].tolist() == [750.0, 0.0]

    def test_numeric_strings_are_validated_without_rewriting_tuition(self) -> None:
        result = self._derive(
            _person_table(
                [
                    {"ED_VAL": "300", "qualified_tuition_expenses": "1200"},
                ]
            )
        )

        assert result["educational_assistance"].tolist() == [300.0]
        assert result["qualified_tuition_expenses"].tolist() == ["1200"]
        for column in _EXPECTED_AOTC_COLUMNS:
            assert result[column].tolist() == [True]

    @pytest.mark.parametrize(
        ("column", "value"),
        [
            ("ED_VAL", np.nan),
            ("ED_VAL", np.inf),
            ("ED_VAL", "not-a-number"),
            ("qualified_tuition_expenses", np.nan),
            ("qualified_tuition_expenses", np.inf),
            ("qualified_tuition_expenses", "not-a-number"),
        ],
    )
    def test_nonnumeric_or_nonfinite_amount_is_refused(
        self, column: str, value: object
    ) -> None:
        with pytest.raises(
            SourceRuntimeError,
            match=rf"{column!r} contains 1 nonnumeric or nonfinite value",
        ):
            self._derive(_person_table([{column: value}]))

    @pytest.mark.parametrize("column", ["ED_VAL", "qualified_tuition_expenses"])
    def test_negative_amount_is_refused(self, column: str) -> None:
        with pytest.raises(
            SourceRuntimeError,
            match=rf"{column!r} contains 1 negative value",
        ):
            self._derive(_person_table([{column: -1.0}]))

    @pytest.mark.parametrize("missing", US_EDUCATION_INPUTS_REQUIRED_SOURCE_COLUMNS)
    def test_missing_source_column_is_named(self, missing: str) -> None:
        table = _person_table([{}]).drop(columns=[missing])
        with pytest.raises(SourceRuntimeError, match=missing):
            self._derive(table)

    def test_requires_person_table_first(self) -> None:
        with pytest.raises(SourceRuntimeError, match="person table"):
            derive_us_education_inputs_from_manifest(None, _operation(), None)

    def test_unexpected_parameters_are_refused(self) -> None:
        operation_spec = SourceStageSpec.from_mapping(
            {
                "stage": US_EDUCATION_INPUTS_STAGE_NAME,
                "survey": "test ASEC + PUF",
                "source": "https://example.com",
                "grain": "person",
                "operations": [
                    {"kind": "read_table", "table": "person"},
                    {"kind": "derive_education_inputs", "surprise": True},
                ],
                "outputs": list(US_EDUCATION_INPUTS_OUTPUT_COLUMNS),
            }
        )
        with pytest.raises(SourceRuntimeError, match="surprise"):
            derive_us_education_inputs_from_manifest(
                _person_table([{}]), operation_spec.operations[1], None
            )


class TestFrameIntegration:
    def test_with_inputs_writes_the_complete_family(self) -> None:
        frame = with_us_education_inputs(
            _us_frame(
                [
                    {"ED_VAL": 600.0, "qualified_tuition_expenses": 0.0},
                    {"ED_VAL": 0.0, "qualified_tuition_expenses": 2_000.0},
                ]
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = frame.table("person")

        assert set(_EXPECTED_OUTPUT_COLUMNS).issubset(person.columns)
        assert person["educational_assistance"].tolist() == [600.0, 0.0]
        for column in _EXPECTED_AOTC_COLUMNS:
            assert person[column].tolist() == [False, True]

    def test_with_inputs_does_not_rewrite_upstream_tuition(self) -> None:
        frame = _us_frame(
            [
                {"ED_VAL": 600.0, "qualified_tuition_expenses": 0.0},
                {"ED_VAL": 0.0, "qualified_tuition_expenses": 2_000.25},
            ]
        )
        frame = frame.with_columns(
            "person",
            qualified_tuition_expenses=frame.table("person")[
                "qualified_tuition_expenses"
            ].astype(np.float32),
        )
        expected = frame.table("person")["qualified_tuition_expenses"]
        expected_bytes = expected.to_numpy().tobytes()

        result = with_us_education_inputs(
            frame,
            seed=0,
            time_period=TIME_PERIOD,
        )
        actual = result.table("person")["qualified_tuition_expenses"]

        assert actual.dtype == expected.dtype == np.dtype("float32")
        assert actual.to_numpy().tobytes() == expected_bytes

    def test_frame_with_coherent_signal_passes_through_untouched(self) -> None:
        derived = with_us_education_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        again = with_us_education_inputs(derived, seed=1, time_period=TIME_PERIOD)
        assert again is derived

    def test_incoherent_default_surface_is_healed_from_sources(self) -> None:
        constants = {
            "educational_assistance": 0.0,
            **{column: False for column in _EXPECTED_AOTC_COLUMNS},
        }
        frame = with_us_education_inputs(
            _us_frame(
                [
                    {
                        "ED_VAL": 900.0,
                        "qualified_tuition_expenses": 1_500.0,
                        **constants,
                    },
                    {**constants},
                ]
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = frame.table("person")

        assert person["educational_assistance"].tolist() == [900.0, 0.0]
        for column in _EXPECTED_AOTC_COLUMNS:
            assert person[column].tolist() == [True, False]

    def test_missing_sources_without_a_complete_surface_raise(self) -> None:
        frame = _us_frame([{}])
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        tables["person"] = tables["person"].drop(
            columns=list(US_EDUCATION_INPUTS_REQUIRED_SOURCE_COLUMNS)
        )
        stripped = Frame(
            tables,
            frame.schema,
            {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        )

        with pytest.raises(SourceRuntimeError, match="ED_VAL"):
            with_us_education_inputs(stripped, seed=0, time_period=TIME_PERIOD)

    def test_puf_support_to_education_stage_preserves_real_source_signal(
        self,
    ) -> None:
        rows = [{"ED_VAL": 1_000.0} for _ in range(4)]
        rows.extend({} for _ in range(96))
        for row in rows:
            row["tax_unit_role_input"] = "HEAD"
            row["age"] = 21
            row["is_full_time_college_student"] = True
        expanded = clone_us_frame_for_puf_support(_us_frame(rows))
        donor = pd.DataFrame(
            {
                "puf_predictor_tax_unit_person_count": np.ones(100),
                "puf_aotc_credit_total": [1_000.0, 2_500.0, *([0.0] * 98)],
                "puf_llc_tuition_total": np.zeros(100),
                "weight": np.ones(100),
            }
        )

        imputed = impute_us_puf_tax_detail_support(
            expanded,
            donor,
            predictors=("puf_predictor_tax_unit_person_count",),
            person_outputs=("puf_aotc_credit_total", "puf_llc_tuition_total"),
            tax_unit_outputs=(),
            seed=0,
            n_estimators=20,
            tail_bound_diagnostics=[],
        )
        person = imputed.table("person")
        channel = person[support_channel_column("person")]
        assert not person.loc[
            channel == BASE_ASEC_SUPPORT_CHANNEL,
            "qualified_tuition_expenses",
        ].any()
        assert (
            person.loc[
                channel == PUF_TAX_DETAIL_SUPPORT_CHANNEL,
                "qualified_tuition_expenses",
            ]
            .gt(0)
            .any()
        )

        result = with_us_education_inputs(
            imputed,
            seed=0,
            time_period=TIME_PERIOD,
        )

        gate = us_education_inputs_signal_gate(result)
        assert gate.passed, gate.failures
        result_person = result.table("person")
        tuition_positive = result_person["qualified_tuition_expenses"] > 0
        for column in _EXPECTED_AOTC_COLUMNS:
            assert result_person[column].equals(tuition_positive)


class TestGate:
    def test_plausible_surface_passes(self) -> None:
        frame = with_us_education_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )

        summary = us_education_inputs_summary(frame)
        gate = us_education_inputs_signal_gate(frame)

        assert gate.passed, gate.failures
        assert gate.details == summary

    def test_missing_columns_fail(self) -> None:
        gate = us_education_inputs_signal_gate(_us_frame([{}]))
        assert not gate.passed
        assert any("missing" in failure for failure in gate.failures)

    def test_all_zero_surface_fails(self) -> None:
        rows = [
            {
                "educational_assistance": 0.0,
                **dict.fromkeys(
                    (*_EXPECTED_AOTC_COLUMNS, *_EXPECTED_LLC_COLUMNS), False
                ),
            }
            for _ in range(20)
        ]
        gate = us_education_inputs_signal_gate(_us_frame(rows))

        assert not gate.passed
        assert any(
            token in " ".join(gate.failures).lower()
            for token in ("constant", "zero", "share")
        )

    def test_flag_disagreeing_with_positive_tuition_fails(self) -> None:
        frame = with_us_education_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person")
        person.loc[0, "has_american_opportunity_credit_institution_ein"] = False
        frame = frame.replace_tables(person=person)

        gate = us_education_inputs_signal_gate(frame)

        assert not gate.passed
        message = " ".join(gate.failures).lower()
        assert any(token in message for token in ("coher", "match", "disagree"))


@pytest.mark.parametrize("policy", ["legacy_zero_fill", "preserve_nulls"])
def test_placement_survives_education_and_preserves_survey(policy):
    rows = _plausible_rows()
    for row in rows:
        row.update(
            age=23, is_full_time_college_student=True, tax_unit_role_input="HEAD"
        )
    cloned = clone_us_frame_for_puf_support(
        _us_frame(rows, household_weights=[2.0] * 100)
    )
    predictions = pd.DataFrame(
        {
            EDUCATION_TOTALS[0]: [2_300.0, *([0.0] * 99)],
            EDUCATION_TOTALS[1]: [0.0, 7_000.0, *([0.0] * 98)],
        },
        index=cloned.table("tax_unit").index[100:],
    )
    records, full = [], {}
    placed = finalize_us_puf_tax_detail_predictions(
        cloned,
        predictions.assign(weight=1.0),
        predictions.copy(),
        person_outputs=EDUCATION_TOTALS,
        tax_unit_outputs=(),
        seed=73,
        tail_bound_diagnostics=records,
        education_receipt=full,
        absent_cells=policy,
    )
    assert records[-1]["rule"] == "education_placement"
    # Only the full receipt has the drawn and unplaced credit.
    assert {"drawn_aotc_credit", "unplaced_aotc_credit"} <= set(full) - set(records[-1])
    # The bound's own record would show the one draw that carries each total.
    bounds = {
        row["output"]: row
        for row in records
        if row["rule"] == PUF_TAX_DETAIL_RECIPIENT_SHARE_BOUND_RULE
    }
    for name in EDUCATION_TOTALS:
        assert bounds[name]["recipient_count"] == 100
        assert bounds[name]["largest_weighted_draw_before"] is None
        assert bounds[name]["largest_weighted_draw_after"] is None
    finished = with_us_education_inputs(placed, seed=73, time_period=2024)
    for entity in finished.entities:
        assert set(EDUCATION_TOTALS).isdisjoint(finished.table(entity).columns)
    person = finished.table("person")
    assert person["qualified_tuition_expenses"].iloc[:2].tolist() == [1_000, 4_000]
    assert person["qualified_tuition_expenses"].iloc[100:102].tolist() == [3_200, 7_000]
    for column in _EXPECTED_AOTC_COLUMNS:
        assert person[column].iloc[[0, 1, 100, 101]].tolist() == [
            True,
            True,
            True,
            False,
        ]
    for column in _EXPECTED_LLC_COLUMNS:
        assert person[column].iloc[[0, 1, 100, 101]].tolist() == [
            False,
            False,
            False,
            True,
        ]
    gate = us_education_inputs_signal_gate(finished)
    assert gate.passed, gate.failures
    channels = gate.details["channels"]
    assert channels[PUF_TAX_DETAIL_SUPPORT_CHANNEL]["by_kind"] == {
        "llc": {"weighted_students": 1, "weighted_tuition": 7_000},
        "aotc": {"weighted_students": 1, "weighted_tuition": 3_200},
    }
    assert channels[BASE_ASEC_SUPPORT_CHANNEL]["by_kind"]["aotc"] == {
        "weighted_students": 2,
        "weighted_tuition": 5_000,
    }


def test_gate_requires_one_whole_set_or_neither():
    frame = with_us_education_inputs(
        _us_frame(_plausible_rows()), seed=1, time_period=2024
    )
    person = frame.table("person").copy()
    person.loc[0, list(_EXPECTED_LLC_COLUMNS)] = True
    person.loc[1, list(_EXPECTED_AOTC_COLUMNS)] = False
    person.loc[2, _EXPECTED_LLC_COLUMNS[0]] = True
    person.loc[3, list(_EXPECTED_LLC_COLUMNS)] = True
    gate = us_education_inputs_signal_gate(frame.replace_tables(person=person))
    assert not gate.passed
    assert gate.details["incoherent_credit_facts"] == 4


def test_survey_credit_requires_student_and_tuition_at_most_four_thousand():
    table = _person_table(
        [
            {"qualified_tuition_expenses": 4_000.0},
            {"qualified_tuition_expenses": 4_000.01},
            {
                "qualified_tuition_expenses": 200.0,
                "is_full_time_college_student": False,
            },
            {"qualified_tuition_expenses": 0.0},
        ]
    )
    result = derive_us_education_inputs_from_manifest(table, _operation(), None)
    pd.testing.assert_series_equal(
        result["qualified_tuition_expenses"], table["qualified_tuition_expenses"]
    )
    for name in _EXPECTED_AOTC_COLUMNS:
        assert result[name].tolist() == [True, False, False, False]
    for name in _EXPECTED_LLC_COLUMNS:
        assert result[name].tolist() == [False, True, True, False]


@pytest.mark.parametrize("fact", _EXPECTED_LLC_COLUMNS)
def test_lifetime_fact_without_support_metadata_is_refused(fact):
    frame = _us_frame([{fact: True, "qualified_tuition_expenses": 1_000.0}])
    with pytest.raises(SourceRuntimeError, match="support metadata"):
        with_us_education_inputs(frame, seed=0, time_period=TIME_PERIOD)
    with pytest.raises(SourceRuntimeError, match="support metadata"):
        derive_us_education_inputs_from_manifest(
            frame.table("person"), _operation(), None
        )


def test_old_base_requires_rebuild_before_sidecar_lookup():
    frame = _us_frame([dict.fromkeys(_EXPECTED_AOTC_COLUMNS, True)])
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = tables["person"].drop(columns=["ED_VAL"])
    old = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    with pytest.raises(SourceRuntimeError, match="predates.*must be rebuilt"):
        with_us_education_inputs(old, seed=0, time_period=TIME_PERIOD)


def test_thinning_and_level_gap_keep_whole_credits():
    rows = [
        {
            "person_household_id": h,
            "age": age,
            "is_full_time_college_student": age < 25,
            "tax_unit_role_input": "HEAD" if age == 50 else "DEPENDENT",
        }
        for h in range(1, 41)
        for age in (50, 19, 20)
    ]
    frame = clone_us_frame_for_puf_support(
        _us_frame(rows, household_weights=[2.0] * 40)
    )
    copies = frame.table("tax_unit").iloc[40:]
    ids = copies["tax_unit_id"].to_numpy()
    order = keyed_tie_order(
        np.zeros(40), ids, seed=73, salt="education_credit_carriers"
    )
    draws = np.empty(40)
    draws[order] = [2_500.0, 5_000.0] * 20
    predictions = pd.DataFrame(
        {AOTC_TOTAL: draws, LLC_TOTAL: 1_000.0}, index=copies.index
    )
    # The donor share calls for 19.75 returns. The nearest prefix has 20.
    donor = pd.DataFrame(
        {
            AOTC_TOTAL: [2_500.0, *([5_000.0] * 18), 0.0],
            LLC_TOTAL: [1_000.0, *([2_000.0] * 18), 0.0],
            "weight": [1.75, *([1.0] * 18), 20.25],
        }
    )
    records = []
    result = finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        predictions,
        person_outputs=EDUCATION_TOTALS,
        tax_unit_outputs=(),
        seed=73,
        tail_bound_diagnostics=records,
        recipient_share_bound_outputs=(),
    )
    people = result.table("person").iloc[len(rows) :]
    tuition = people["qualified_tuition_expenses"]
    opportunity = tuition.where(people[_EXPECTED_AOTC_COLUMNS[0]], 0)
    students = (
        opportunity.gt(0).groupby(people["person_tax_unit_id"]).sum().reindex(ids)
    )
    assert students.to_numpy()[order].tolist() == [1, 2] * 10 + [0] * 20
    assert set(opportunity.unique()) == {0, 4_000}
    lifetime = tuition.loc[people[_EXPECTED_LLC_COLUMNS[0]]]
    assert len(lifetime) == 19
    np.testing.assert_allclose(lifetime, (1_750 + 36_000) / 19.75)
    # The file shows the placed tuition, so the pin's record of 19 donors and 40
    # copies would give away what placement drops.
    (pin,) = [row for row in records if row["output"] == LLC_TOTAL and "legs" in row]
    assert pin["legs"]["positive"] == {
        "status": "pinned",
        "factor": None,
        "arm_over_donor_level_before": None,
        "arm_carrier_rate": None,
        "withheld": True,
    }
    # 20 of 19.75 returns, 30 of 37.75 students and 75,000 of 94,375 dollars.
    assert records[-1]["aotc_draw_to_donor"] == {
        "returns": 1.01,
        "students": 0.79,
        "credit": 0.79,
    }


def test_thinning_can_drop_every_credit_near_a_zero_share():
    rows = [{"person_household_id": h, "age": 20} for h in range(1, 5)]
    frame = clone_us_frame_for_puf_support(_us_frame(rows, household_weights=[2.0] * 4))
    tables = {name: frame.table(name).copy() for name in frame.entities}
    units = tables["tax_unit"]
    for rate, kept in ((0.001, 0), (0.3, 1), (1.0, 4)):
        units[AOTC_TOTAL] = [0.0] * 4 + [2_500.0] * 4
        _sparsify_tax_unit_output_to_donor_positive_rate(
            tables,
            column=AOTC_TOTAL,
            donor_positive_rate=rate,
            household_weights=frame.weights_for("household").values,
            tax_unit_clone_index="tax_unit_support_clone_index",
            puf_role_only=True,
            seed=73,
        )
        assert sorted(units[AOTC_TOTAL])[-4:] == [0] * (4 - kept) + [2_500] * kept


def test_credit_ratios_need_ten_carriers_on_both_sides():
    enough = pd.DataFrame({AOTC_TOTAL: [2_500] * 10, "weight": 1})
    small = enough.copy()
    small.loc[0, "weight"] = 0
    for donor, copies in ((small, enough), (enough, small)):
        assert _credit_draw_ratios(donor, copies) is None


def test_separate_filing_status_reaches_placement():
    rows = [
        {"age": 20, "tax_unit_role_input": "HEAD", "is_full_time_college_student": True}
        for _ in range(3)
    ]
    frame = clone_us_frame_for_puf_support(_us_frame(rows, household_weights=[2.0] * 3))
    frame = frame.with_columns(
        "tax_unit", filing_status_input=np.array(["SEPARATE", "SEPARATE", "SINGLE"] * 2)
    )
    predictions = pd.DataFrame(
        {AOTC_TOTAL: [2_500.0, 0.0, 0.0], LLC_TOTAL: [0.0, 800.0, 0.0]},
        index=frame.table("tax_unit").index[3:],
    )
    records = []
    placed = finalize_us_puf_tax_detail_predictions(
        frame,
        predictions.assign(weight=1.0),
        predictions.copy(),
        person_outputs=EDUCATION_TOTALS,
        tax_unit_outputs=(),
        seed=73,
        tail_bound_diagnostics=records,
    )
    assert placed.table("person")["qualified_tuition_expenses"].iloc[3:].tolist() == [
        0,
        800,
        4_000,
    ]
    assert records[-1]["separate_llc_withheld"]
    assert records[-1]["separate_llc_returns"] is None


def _with_raw_source_ids(frame):
    return frame.replace_tables(
        **{
            entity: frame.table(entity).assign(
                **{
                    spine_source_id_column(entity): frame.table(entity)[
                        support_source_id_column(entity)
                    ]
                }
            )
            for entity in frame.entities
        }
    )


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_only_the_retiring_pool_reads_a_missing_student_flag_as_no(missing):
    # An assembled pool carries raw source IDs. The base builder's table
    # doesn't, and has no other step that fills the flag.
    rows = [
        {"age": 20, "tax_unit_role_input": "HEAD", "is_full_time_college_student": True}
        for _ in range(2)
    ]
    frame = clone_us_frame_for_puf_support(_us_frame(rows, household_weights=[2.0] * 2))
    people = frame.table("person")
    student = "is_full_time_college_student"
    flags = people[student].astype(object)
    flags.iloc[2] = missing
    base = frame.replace_tables(person=people.assign(**{student: flags}))
    frame = _with_raw_source_ids(base)
    predictions = pd.DataFrame(
        {AOTC_TOTAL: [2_500.0, 0.0], LLC_TOTAL: [0.0, 0.0]},
        index=frame.table("tax_unit").index[2:],
    )

    def finalize(policy, frame=frame):
        return finalize_us_puf_tax_detail_predictions(
            frame,
            predictions.assign(weight=1.0),
            predictions.copy(),
            person_outputs=EDUCATION_TOTALS,
            tax_unit_outputs=(),
            seed=73,
            tail_bound_diagnostics=[],
            absent_cells=policy,
        )

    for policy, source in (("preserve_nulls", frame), ("legacy_zero_fill", base)):
        with pytest.raises(ValueError, match="known college student flag"):
            finalize(policy, source)
    for wrong in (2, 1, 0.0, "True"):
        broken = flags.copy()
        broken.iloc[2] = wrong
        with pytest.raises(ValueError, match="known college student flag"):
            finalize(
                "legacy_zero_fill",
                frame.replace_tables(
                    person=frame.table("person").assign(**{student: broken})
                ),
            )
    placed = finalize("legacy_zero_fill").table("person")
    # The person with no flag can't hold the credit, so it moves to the other.
    assert placed["qualified_tuition_expenses"].iloc[2:].tolist() == [0, 4_000]
    assert placed["is_full_time_college_student"].iloc[3] is True
    assert pd.isna(placed["is_full_time_college_student"].iloc[2])

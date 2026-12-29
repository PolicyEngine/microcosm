"""US SNAP eligibility/exemption inputs stage tests (microcosm #244/#248)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime import (
    US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
    US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
    US_ELIGIBILITY_INPUTS_REQUIRED_SOURCE_COLUMNS,
    US_ELIGIBILITY_INPUTS_STAGE_NAME,
    derive_us_eligibility_inputs_from_manifest,
    us_eligibility_inputs_signal_gate,
    us_eligibility_inputs_stage_spec,
    us_eligibility_inputs_summary,
    with_us_eligibility_inputs,
)
from microcosm.build.us_runtime.eligibility_inputs import _own_children_in_household
from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
from microcosm.build.us_runtime.source_runtime import us_source_operation_handlers
from microcosm.build.us_runtime.support_provenance import support_clone_index_column
from microcosm.build.us_runtime.survivor_income import (
    US_SURVIVOR_AND_ASSISTANCE_INPUTS,
    US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_declared_thresholds import at_declared_thresholds

# The battery calls these at the thresholds us/checks.json declares.
us_eligibility_inputs_signal_gate = at_declared_thresholds(
    us_eligibility_inputs_signal_gate, "us_national_eligibility_inputs"
)
us_eligibility_inputs_summary = at_declared_thresholds(
    us_eligibility_inputs_summary, "us_national_eligibility_inputs"
)

TIME_PERIOD = 2024

_RAW_BASELINE = {
    "PEDISDRS": 2,
    "PEDISEAR": 2,
    "PEDISEYE": 2,
    "PEDISOUT": 2,
    "PEDISPHY": 2,
    "PEDISREM": 2,
    "A_HSCOL": 0,
    "A_FTPT": 0,
    "PEPAR1": -1,
    "PEPAR2": -1,
    "PH_SEQ": 1,
    "VET_VAL": 0,
    "SSI_VAL": 0,
    "A_AGE": 40,
}


def _person_table(rows: list[dict]) -> pd.DataFrame:
    """A raw-ASEC person table: baseline is a no-flag adult."""

    records = []
    for index, row in enumerate(rows):
        record = dict(_RAW_BASELINE)
        record["A_LINENO"] = index + 1
        record.update(row)
        record.setdefault("person_id", index + 1)
        record.setdefault("person_household_id", record["PH_SEQ"])
        records.append(record)
    return pd.DataFrame(records)


def _us_frame(
    person_rows: list[dict],
    *,
    household_weights: list[float] | None = None,
) -> Frame:
    person = _person_table(person_rows)
    n = len(person)
    household_ids = person["person_household_id"].to_numpy()
    unique_households = np.unique(household_ids)
    person["person_tax_unit_id"] = person["person_household_id"] + 1_000
    person["person_spm_unit_id"] = person["person_household_id"] + 2_000
    person["person_family_id"] = person["person_household_id"] + 3_000
    person["person_marital_unit_id"] = np.arange(n, dtype="int64") + 4_000
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": unique_households}),
        "tax_unit": pd.DataFrame({"tax_unit_id": unique_households + 1_000}),
        "spm_unit": pd.DataFrame({"spm_unit_id": unique_households + 2_000}),
        "family": pd.DataFrame({"family_id": unique_households + 3_000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.arange(n, dtype="int64") + 4_000}
        ),
    }
    weights = household_weights or [1.0] * len(unique_households)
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


def _replace_person(frame: Frame, person: pd.DataFrame) -> Frame:
    """The frame with a hand-edited person table, for gate-failure cases."""

    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = person
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _plausible_rows() -> list[dict]:
    """Fifty persons whose weighted shares land inside every band.

    Layout (single household, lines 1-50): parents on lines 1-10, their
    children on lines 11-20 (one child per parent), four disabled persons
    (three difficulty items, one via the reported-SSI alignment), two
    full-time college students, one veteran with payments, and no-flag
    adult fillers. Shares: disabled 0.08, students 0.04, parents 0.20,
    veterans' payments 0.02.
    """

    rows: list[dict] = [{} for _ in range(10)]  # lines 1-10: parents
    rows += [
        # lines 11-20: one child per parent. The first child names a second
        # parent as well, so parent_2_id carries signal without moving the
        # parent share: line 2 already parents line 12.
        {"PEPAR1": parent_line, "PEPAR2": 2, "A_AGE": 8}
        if parent_line == 1
        else {"PEPAR1": parent_line, "A_AGE": 8}
        for parent_line in range(1, 11)
    ]
    rows += [
        {"PEDISPHY": 1},
        {"PEDISREM": 1},
        {"PEDISEYE": 1},
        {"SSI_VAL": 6_000, "A_AGE": 45},
    ]  # 4 disabled (one also blind, keeping is_blind non-constant)
    rows += [{"A_HSCOL": 2, "A_FTPT": 1, "A_AGE": 20} for _ in range(2)]  # 2 students
    rows += [{"VET_VAL": 12_000}]  # 1 veteran
    rows += [{} for _ in range(23)]  # fillers to 50
    assert len(rows) == 50
    return rows


_PARENT_INDEX = 0
_CHILD_INDEX = 10
_DISABLED_INDEX = 20
_SSI_ALIGNED_INDEX = 23
_STUDENT_INDEX = 24
_VETERAN_INDEX = 26


class TestManifestDeclaration:
    def test_stage_is_declared_with_its_output_columns(self) -> None:
        spec = us_eligibility_inputs_stage_spec()
        assert spec.stage == US_ELIGIBILITY_INPUTS_STAGE_NAME
        assert tuple(spec.outputs) == (
            *US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS,
            *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
        )
        assert set(spec.nonnegative_outputs) == {
            "own_children_in_household",
            *US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
            "veterans_benefits",
            *US_SURVIVOR_AND_ASSISTANCE_INPUTS,
        }

    def test_parent_ids_are_declared_outputs(self) -> None:
        assert US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS == (
            "parent_1_id",
            "parent_2_id",
        )
        assert set(US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS) <= set(
            US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS
        )

    def test_handler_is_registered(self) -> None:
        handlers = us_source_operation_handlers()
        assert (
            handlers["derive_eligibility_inputs"]
            is derive_us_eligibility_inputs_from_manifest
        )


class TestDerivation:
    def _derive(self, table: pd.DataFrame) -> pd.DataFrame:
        spec = us_eligibility_inputs_stage_spec()
        operation = next(
            op for op in spec.operations if op.kind == "derive_eligibility_inputs"
        )
        return derive_us_eligibility_inputs_from_manifest(table, operation, None)

    def test_any_difficulty_item_flags_disability(self) -> None:
        table = _person_table(
            [{column: 1} for column in ("PEDISDRS", "PEDISEAR", "PEDISREM")] + [{}]
        )
        result = self._derive(table)
        assert result["is_disabled"].tolist() == [True, True, True, False]

    def test_reported_ssi_under_65_flags_disability(self) -> None:
        table = _person_table(
            [
                {"SSI_VAL": 5_000, "A_AGE": 40},
                {"SSI_VAL": 5_000, "A_AGE": 70},
                {"SSI_VAL": 0, "A_AGE": 40},
            ]
        )
        result = self._derive(table)
        assert result["is_disabled"].tolist() == [True, False, False]

    def test_blindness_maps_the_eye_item_only(self) -> None:
        table = _person_table([{"PEDISEYE": 1}, {"PEDISPHY": 1}])
        result = self._derive(table)
        assert result["is_blind"].tolist() == [True, False]

    def test_full_time_college_requires_both_enrollment_and_full_time(self) -> None:
        table = _person_table(
            [
                {"A_HSCOL": 2, "A_FTPT": 1},
                {"A_HSCOL": 2, "A_FTPT": 2},
                {"A_HSCOL": 1, "A_FTPT": 1},
                {},
            ]
        )
        result = self._derive(table)
        assert result["is_full_time_college_student"].tolist() == [
            True,
            False,
            False,
            False,
        ]

    def test_children_counted_per_parent_through_both_pointers(self) -> None:
        table = _person_table(
            [
                {},  # line 1: parent of lines 3 and 4
                {},  # line 2: second parent of line 3 only
                {"PEPAR1": 1, "PEPAR2": 2, "A_AGE": 9},
                {"PEPAR1": 1, "A_AGE": 12},
            ]
        )
        result = self._derive(table)
        assert result["own_children_in_household"].tolist() == [2.0, 1.0, 0.0, 0.0]

    def test_parent_pointers_do_not_cross_households(self) -> None:
        table = _person_table(
            [
                {"PH_SEQ": 1, "A_LINENO": 1},
                {"PH_SEQ": 2, "A_LINENO": 1},
                {"PH_SEQ": 2, "A_LINENO": 2, "PEPAR1": 1, "A_AGE": 8},
            ]
        )
        result = self._derive(table)
        assert result["own_children_in_household"].tolist() == [0.0, 1.0, 0.0]

    def test_two_parent_household_resolves_both_pointers(self) -> None:
        table = _person_table(
            [
                {},  # line 1 / person_id 1: parent
                {},  # line 2 / person_id 2: parent
                {"PEPAR1": 1, "PEPAR2": 2, "A_AGE": 9},
            ]
        )
        result = self._derive(table)
        assert result["parent_1_id"].tolist() == [0, 0, 1]
        assert result["parent_2_id"].tolist() == [0, 0, 2]
        assert result["own_children_in_household"].tolist() == [1.0, 1.0, 0.0]

    def test_single_parent_leaves_the_second_pointer_unset(self) -> None:
        table = _person_table([{}, {"PEPAR1": 1, "A_AGE": 4}])
        result = self._derive(table)
        assert result["parent_1_id"].tolist() == [0, 1]
        assert result["parent_2_id"].tolist() == [0, 0]

    def test_three_generation_household_points_children_at_their_own_parent(
        self,
    ) -> None:
        # Line 1 grandparent, line 2 their adult child, line 3 the grandchild.
        # The grandchild's pointer names line 2 only: the count-based proxy
        # would treat the grandparent as a second parent (microcosm#884).
        table = _person_table(
            [
                {"A_AGE": 62},
                {"PEPAR1": 1, "A_AGE": 30},
                {"PEPAR1": 2, "A_AGE": 6},
            ]
        )
        result = self._derive(table)
        assert result["parent_1_id"].tolist() == [0, 1, 2]
        assert result["parent_2_id"].tolist() == [0, 0, 0]
        assert result["own_children_in_household"].tolist() == [1.0, 1.0, 0.0]

    def test_unresolved_pointer_reads_zero(self) -> None:
        # Line 9 does not exist in the household, and line 1 of the other
        # household is not reachable from household 2.
        table = _person_table(
            [
                {"PH_SEQ": 1, "A_LINENO": 1},
                {"PH_SEQ": 2, "A_LINENO": 1},
                {"PH_SEQ": 2, "A_LINENO": 2, "PEPAR1": 9, "PEPAR2": 1, "A_AGE": 8},
            ]
        )
        result = self._derive(table)
        assert result["parent_1_id"].tolist() == [0, 0, 0]
        assert result["parent_2_id"].tolist() == [0, 0, 2]

    def test_absent_pointer_sentinels_read_zero(self) -> None:
        table = _person_table([{}, {"PEPAR1": 0, "PEPAR2": -1, "A_AGE": 8}])
        result = self._derive(table)
        assert result["parent_1_id"].tolist() == [0, 0]
        assert result["parent_2_id"].tolist() == [0, 0]

    def test_parent_ids_are_int64_not_float(self) -> None:
        table = _person_table([{}, {"PEPAR1": 1, "A_AGE": 8}])
        result = self._derive(table)
        for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS:
            assert result[column].dtype == np.int64

    def test_parent_ids_use_person_id_not_the_line_number(self) -> None:
        table = _person_table([{"person_id": 5_000}, {"PEPAR1": 1, "A_AGE": 8}])
        result = self._derive(table)
        assert result["parent_1_id"].tolist() == [0, 5_000]

    def test_missing_person_id_is_named(self) -> None:
        table = _person_table([{}, {"PEPAR1": 1, "A_AGE": 8}]).drop(
            columns=["person_id"]
        )
        with pytest.raises(SourceRuntimeError, match="person_id"):
            self._derive(table)

    def test_repeated_household_line_is_refused(self) -> None:
        table = _person_table(
            [
                {"PH_SEQ": 1, "A_LINENO": 1},
                {"PH_SEQ": 1, "A_LINENO": 1},
            ]
        )
        with pytest.raises(SourceRuntimeError, match="repeats line"):
            self._derive(table)

    def test_veterans_benefits_map_vet_val_and_clip_negatives(self) -> None:
        table = _person_table([{"VET_VAL": 8_400}, {"VET_VAL": -1}, {}])
        result = self._derive(table)
        assert result["veterans_benefits"].tolist() == [8_400.0, 0.0, 0.0]

    def test_missing_raw_column_is_named(self) -> None:
        table = _person_table([{}]).drop(columns=["VET_VAL"])
        with pytest.raises(SourceRuntimeError, match="VET_VAL"):
            self._derive(table)

    def test_requires_person_table_first(self) -> None:
        spec = us_eligibility_inputs_stage_spec()
        operation = next(
            op for op in spec.operations if op.kind == "derive_eligibility_inputs"
        )
        with pytest.raises(SourceRuntimeError, match="person table"):
            derive_us_eligibility_inputs_from_manifest(None, operation, None)

    def test_unexpected_parameters_are_refused(self) -> None:
        operation_spec = SourceStageSpec.from_mapping(
            {
                "stage": US_ELIGIBILITY_INPUTS_STAGE_NAME,
                "survey": "test ASEC",
                "source": "https://example.com",
                "grain": "person",
                "operations": [
                    {"kind": "read_table", "table": "person"},
                    {"kind": "derive_eligibility_inputs", "surprise": True},
                ],
                "outputs": list(US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS),
            }
        )
        operation = operation_spec.operations[1]
        with pytest.raises(SourceRuntimeError, match="surprise"):
            derive_us_eligibility_inputs_from_manifest(
                _person_table([{}]), operation, None
            )


class TestFrameIntegration:
    def test_with_us_eligibility_inputs_writes_every_output_column(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person")
        for column in US_ELIGIBILITY_INPUTS_OUTPUT_COLUMNS:
            assert column in person.columns
        assert bool(person["is_disabled"].iloc[_DISABLED_INDEX])
        assert bool(person["is_disabled"].iloc[_SSI_ALIGNED_INDEX])
        assert bool(person["is_full_time_college_student"].iloc[_STUDENT_INDEX])
        assert person["own_children_in_household"].iloc[_PARENT_INDEX] == 1.0
        assert person["own_children_in_household"].iloc[_CHILD_INDEX] == 0.0
        assert person["veterans_benefits"].iloc[_VETERAN_INDEX] == 12_000.0

    def test_parent_pointer_count_is_derived_once_then_cloned(self) -> None:
        direct = with_us_eligibility_inputs(
            _us_frame([{}, {"PEPAR1": 1, "A_AGE": 8}]),
            seed=0,
            time_period=TIME_PERIOD,
        )
        expanded = clone_us_frame_for_puf_support(direct)
        person = expanded.table("person")
        parent = person["A_LINENO"].eq(1)

        assert set(person.loc[parent, support_clone_index_column("person")]) == {0, 1}
        assert person.loc[parent, "own_children_in_household"].tolist() == [1.0, 1.0]

    def test_a_recount_after_the_clone_keys_on_the_frame_household(self) -> None:
        direct = with_us_eligibility_inputs(
            _us_frame([{}, {"PEPAR1": 1, "A_AGE": 8}]),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = clone_us_frame_for_puf_support(direct).table("person")
        parent = person["A_LINENO"].eq(1).to_numpy()

        # The clone keeps its source's PH_SEQ and line numbers in a household
        # of its own, so only the frame's household id separates the copies.
        assert person.loc[parent, "PH_SEQ"].nunique() == 1
        assert person.loc[parent, "person_household_id"].nunique() == 2
        recount = _own_children_in_household(
            person, household_column="person_household_id"
        )
        np.testing.assert_array_equal(
            recount, person["own_children_in_household"].to_numpy()
        )
        by_ph_seq = _own_children_in_household(person, household_column="PH_SEQ")
        np.testing.assert_array_equal(by_ph_seq[parent], [2.0, 2.0])

    def test_parent_ids_name_the_parent_row_person_id(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person")
        assert person["parent_1_id"].dtype == np.int64
        assert (
            person["parent_1_id"].iloc[_CHILD_INDEX]
            == person["person_id"].iloc[_PARENT_INDEX]
        )
        # The first child names a second parent; every other row is unset.
        assert person["parent_2_id"].iloc[_CHILD_INDEX] == person["person_id"].iloc[1]
        assert person["parent_1_id"].iloc[_PARENT_INDEX] == 0
        assert person["parent_2_id"].iloc[_PARENT_INDEX] == 0

    def test_parent_ids_are_remapped_onto_each_support_clone(self) -> None:
        direct = with_us_eligibility_inputs(
            _us_frame([{}, {"PEPAR1": 1, "A_AGE": 8}]),
            seed=0,
            time_period=TIME_PERIOD,
        )
        expanded = clone_us_frame_for_puf_support(direct)
        person = expanded.table("person")
        clone_column = support_clone_index_column("person")
        for clone_index in sorted(person[clone_column].unique()):
            arm = person[person[clone_column] == clone_index]
            child = arm[arm["A_LINENO"] == 2].iloc[0]
            parent = arm[arm["A_LINENO"] == 1].iloc[0]
            # The pointer must name this arm's parent, not the other arm's.
            assert child["parent_1_id"] == parent["person_id"]
            assert child["parent_1_id"] in set(arm["person_id"])
            assert parent["parent_1_id"] == 0

    def test_absent_parent_sentinel_is_not_shifted_by_the_clone(self) -> None:
        direct = with_us_eligibility_inputs(
            _us_frame([{}, {"PEPAR1": 1, "A_AGE": 8}]),
            seed=0,
            time_period=TIME_PERIOD,
        )
        expanded = clone_us_frame_for_puf_support(direct)
        person = expanded.table("person")
        parents = person["A_LINENO"].eq(1)
        # 0 means "no parent"; shifting it would mint a valid-looking id.
        assert person.loc[parents, "parent_1_id"].tolist() == [0, 0]
        assert person.loc[parents, "parent_2_id"].tolist() == [0, 0]

    def test_frame_with_signal_passes_through_untouched(self) -> None:
        derived = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        again = with_us_eligibility_inputs(derived, seed=1, time_period=TIME_PERIOD)
        assert again is derived

    def test_constant_default_landmine_is_recomputed_from_raw(self) -> None:
        # The published failure mode: all five columns present but broadcast
        # at their engine defaults (False/0), masking the raw signal.
        constants = {
            "is_disabled": False,
            "is_blind": False,
            "is_full_time_college_student": False,
            "own_children_in_household": 0.0,
            "parent_1_id": 0,
            "parent_2_id": 0,
            "veterans_benefits": 0.0,
        }
        rows = [
            {"PEDISPHY": 1, **constants},
            {**constants},
        ]
        frame = with_us_eligibility_inputs(
            _us_frame(rows), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person")
        assert person["is_disabled"].tolist() == [True, False]

    def test_missing_raw_columns_without_signal_raise(self) -> None:
        frame = _us_frame([{"person_id": 1}])
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        tables["person"] = tables["person"].drop(
            columns=list(US_ELIGIBILITY_INPUTS_REQUIRED_SOURCE_COLUMNS)
        )
        stripped = Frame(
            tables,
            frame.schema,
            {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        )
        with pytest.raises(SourceRuntimeError, match="PEDIS"):
            with_us_eligibility_inputs(stripped, seed=0, time_period=TIME_PERIOD)


class TestGate:
    def test_plausible_distribution_passes(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        gate = us_eligibility_inputs_signal_gate(frame)
        assert gate.passed, gate.failures
        summary = us_eligibility_inputs_summary(frame)
        assert summary["disabled_share"] == pytest.approx(0.08)
        assert summary["full_time_college_student_share"] == pytest.approx(0.04)
        assert summary["parent_share"] == pytest.approx(0.20)
        assert summary["veterans_benefits_share"] == pytest.approx(0.02)

    def test_a_frame_built_with_the_two_incomes_must_carry_both(self) -> None:
        """A frame without their Census columns passes without them (the test
        above); once one of those columns is there, a lost or empty input is a
        defect of the build."""

        rows = _plausible_rows()
        for row in rows:
            row.update(dict.fromkeys(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS, 0))
        rows[30].update(FIN_VAL=3_000)
        rows[31].update(SRVS_VAL=8_000, SUR_SC1=6, SUR_VAL1=8_000)
        frame = with_us_eligibility_inputs(
            _us_frame(rows), seed=0, time_period=TIME_PERIOD
        )
        gate = us_eligibility_inputs_signal_gate(frame)
        assert gate.passed, gate.failures
        person = frame.table("person")
        for column in US_SURVIVOR_AND_ASSISTANCE_INPUTS:
            assert gate.details["unique_counts"][column] == 2
            lost = us_eligibility_inputs_signal_gate(
                _replace_person(frame, person.drop(columns=[column]))
            )
            assert lost.failures == (f"person columns missing: {[column]}.",)
            empty = us_eligibility_inputs_signal_gate(
                _replace_person(frame, person.assign(**{column: 0.0}))
            )
            assert [line.split(":")[0] for line in empty.failures] == [column]

    def test_a_small_sample_can_hold_nobody_with_survivor_income(self) -> None:
        """Nobody told survivor income of codes 6, 7 or 10, so an input of zeros
        is right. Without the Census columns, or with a value that isn't zero,
        the check stops as before."""

        rows = _plausible_rows()
        for row in rows:
            row.update(dict.fromkeys(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS, 0))
        rows[30].update(FIN_VAL=3_000)
        # A survivor's pension: survivor income, and none of it a benefit.
        rows[31].update(SRVS_VAL=8_000, SUR_SC1=1, SUR_VAL1=8_000)
        frame = with_us_eligibility_inputs(
            _us_frame(rows), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person")
        assert person["survivor_benefits"].eq(0.0).all()
        gate = us_eligibility_inputs_signal_gate(frame)
        assert gate.passed, gate.failures
        assert gate.details["unique_counts"]["survivor_benefits"] == 1

        without_answers = person.drop(
            columns=list(US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS)
        )
        without_one = person.drop(columns=["SUR_SC2"])
        for damaged in (
            without_answers,
            without_one,
            person.assign(survivor_benefits=500.0),
            person.assign(survivor_benefits=np.nan),
        ):
            gate = us_eligibility_inputs_signal_gate(_replace_person(frame, damaged))
            assert [line.split(":")[0] for line in gate.failures] == [
                "survivor_benefits"
            ]

    def test_missing_columns_fail(self) -> None:
        gate = us_eligibility_inputs_signal_gate(_us_frame([{}]))
        assert not gate.passed
        assert "missing" in gate.failures[0]

    def test_constant_default_surface_fails(self) -> None:
        constants = {
            "is_disabled": False,
            "is_blind": False,
            "is_full_time_college_student": False,
            "own_children_in_household": 0.0,
            "parent_1_id": 0,
            "parent_2_id": 0,
            "veterans_benefits": 0.0,
        }
        frame = _us_frame([{**constants} for _ in range(4)])
        gate = us_eligibility_inputs_signal_gate(frame)
        assert not gate.passed
        assert any("constant" in failure for failure in gate.failures)

    def test_parent_id_naming_no_person_fails(self) -> None:
        # The failure a missed id remap produces: a pointer that survives
        # into a frame whose person ids have moved.
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").copy()
        person.loc[person.index[_CHILD_INDEX], "parent_1_id"] = 10_000_000
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))
        assert not gate.passed
        assert any("name no person" in failure for failure in gate.failures)

    def test_parent_id_outside_the_household_fails(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(
                [
                    {"PH_SEQ": 1, "A_LINENO": 1},
                    {"PH_SEQ": 1, "A_LINENO": 2, "PEPAR1": 1, "A_AGE": 8},
                    {"PH_SEQ": 2, "A_LINENO": 1},
                    {"PH_SEQ": 2, "A_LINENO": 2, "PEPAR1": 1, "A_AGE": 8},
                ]
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = frame.table("person").copy()
        # Point household 1's child at household 2's parent.
        person.loc[person.index[1], "parent_1_id"] = int(person["person_id"].iloc[2])
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))
        assert not gate.passed
        assert any(
            "outside the pointing person's household" in failure
            for failure in gate.failures
        )

    def test_self_parenting_fails(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").copy()
        index = person.index[_CHILD_INDEX]
        person.loc[index, "parent_1_id"] = int(person.loc[index, "person_id"])
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))
        assert not gate.passed
        assert any("their own parent" in failure for failure in gate.failures)

    def test_count_below_the_pointers_naming_a_person_fails(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").copy()
        person.loc[person.index[_PARENT_INDEX], "own_children_in_household"] = 0.0
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))
        assert not gate.passed
        assert any("named as a parent by more" in failure for failure in gate.failures)

    def test_count_above_the_pointers_passes(self) -> None:
        # ACS rows carry an imputed count with pointers declared unknown, and
        # a cloned id-0 parent keeps a count no pointer can reach.
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").copy()
        person.loc[person.index[_PARENT_INDEX], "own_children_in_household"] = 7.0
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))
        assert gate.passed, gate.failures

    def test_null_parent_id_fails(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").copy()
        person["parent_1_id"] = person["parent_1_id"].astype("float64")
        person.loc[person.index[_CHILD_INDEX], "parent_1_id"] = np.nan
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))
        assert not gate.passed
        assert any("never as null" in failure for failure in gate.failures)

    def test_person_id_zero_cannot_be_named_and_is_reported(self) -> None:
        # person_id is 0-based in production, so one person can never be
        # named by a 0-means-unknown pointer. The gate must not fail on it,
        # and the cost must be visible.
        frame = with_us_eligibility_inputs(
            _us_frame(
                [
                    {"person_id": 0},
                    {"PEPAR1": 1, "A_AGE": 8, "person_id": 1},
                    {"PEDISPHY": 1, "person_id": 2},
                    {"VET_VAL": 9_000, "person_id": 3},
                    {"A_HSCOL": 2, "A_FTPT": 1, "A_AGE": 20, "person_id": 4},
                ]
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = frame.table("person")
        assert person["own_children_in_household"].iloc[0] == 1.0
        assert person["parent_1_id"].iloc[1] == 0
        summary = us_eligibility_inputs_summary(frame)
        assert summary["pointers_unnameable_at_person_id_zero"] == 1
        # The person holding id 0 has a child no pointer can name; the count
        # bound (pointers naming a person <= their count) still holds.
        failures = [
            failure
            for failure in us_eligibility_inputs_signal_gate(frame).failures
            if "parent" in failure
        ]
        assert failures == []

    def test_everyone_disabled_fails_the_share_band(self) -> None:
        rows = [{"PEDISPHY": 1} for _ in range(10)]
        frame = with_us_eligibility_inputs(
            _us_frame(rows), seed=0, time_period=TIME_PERIOD
        )
        gate = us_eligibility_inputs_signal_gate(frame)
        assert not gate.passed
        assert any("disabled share" in failure for failure in gate.failures)


class TestParentIdReworkRegressions:
    """Review of microcosm#1032: existing frames, exact ids, int32 consumers."""

    def test_legacy_frame_passes_through_untouched(self) -> None:
        # A --base-h5 input or an existing pool carries trusted eligibility
        # values that differ from a raw re-derivation. Without the CPS
        # evidence column (PERIDNUM) its pointers cannot be told apart from
        # ACS synthesized links, so it must come out exactly as it went in,
        # without parent ids (TestCarriedFrameParentIds covers frames that
        # carry the evidence).
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").copy()
        person.loc[person.index[_VETERAN_INDEX], "veterans_benefits"] = 24_000.0
        person = person.drop(columns=list(US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS))
        legacy = _replace_person(frame, person)

        result = with_us_eligibility_inputs(legacy, seed=0, time_period=TIME_PERIOD)

        assert result is legacy
        assert result.table("person")["veterans_benefits"].iloc[_VETERAN_INDEX] == (
            24_000.0
        )

    def test_gate_accepts_a_frame_without_parent_ids(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").drop(
            columns=list(US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS)
        )
        assert us_eligibility_inputs_signal_gate(_replace_person(frame, person)).passed

    def test_gate_refuses_one_parent_id_without_its_pair(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").drop(columns=["parent_2_id"])
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))
        assert not gate.passed
        assert any("without their pair" in failure for failure in gate.failures)

    def test_household_ids_past_2_53_are_compared_exactly(self) -> None:
        big = 10**16
        frame = with_us_eligibility_inputs(
            _us_frame(
                [
                    {"PH_SEQ": 1, "A_LINENO": 1, "person_household_id": big},
                    {
                        "PH_SEQ": 1,
                        "A_LINENO": 2,
                        "PEPAR1": 1,
                        "A_AGE": 8,
                        "person_household_id": big,
                    },
                    {"PH_SEQ": 2, "A_LINENO": 1, "person_household_id": big + 1},
                    {
                        "PH_SEQ": 2,
                        "A_LINENO": 2,
                        "PEPAR1": 1,
                        "A_AGE": 8,
                        "person_household_id": big + 1,
                    },
                ]
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = frame.table("person").copy()
        # Swap the two children's parents: counts still match, homes do not.
        first, second = person["parent_1_id"].iloc[1], person["parent_1_id"].iloc[3]
        person.loc[person.index[1], "parent_1_id"] = second
        person.loc[person.index[3], "parent_1_id"] = first
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))

        assert any(
            "outside the pointing person's household" in failure
            for failure in gate.failures
        )

    def test_linked_household_ids_must_fit_int32(self) -> None:
        frame = with_us_eligibility_inputs(
            _us_frame(_plausible_rows()), seed=0, time_period=TIME_PERIOD
        )
        person = frame.table("person").copy()
        shift = 2**32
        person["person_id"] = person["person_id"] + shift
        for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS:
            person[column] = np.where(person[column] > 0, person[column] + shift, 0)
        gate = us_eligibility_inputs_signal_gate(_replace_person(frame, person))

        assert any("int32" in failure for failure in gate.failures)
        # The same links with int32-safe ids pass.
        assert us_eligibility_inputs_signal_gate(frame).passed


def _carried(frame: Frame) -> Frame:
    """The frame as a pre-#884 build stored it: every output but the ids."""

    person = frame.table("person").drop(
        columns=list(US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS)
    )
    return _replace_person(frame, person)


def _with_cps_evidence(rows: list[dict]) -> list[dict]:
    """Rows that carry a CPS PERIDNUM, as every ASEC-lineage row does."""

    return [{"PERIDNUM": f"cps-{index}", **row} for index, row in enumerate(rows)]


def _with_disability_signal(rows: list[dict]) -> list[dict]:
    """Add a disabled adult in a household of their own.

    A carried frame is trusted only when ``is_disabled`` carries signal;
    otherwise the stage recomputes everything from the raw columns.
    """

    return [
        *rows,
        {"PERIDNUM": "cps-disabled", "PH_SEQ": 99, "A_LINENO": 1, "PEDISPHY": 1},
    ]


class TestCarriedFrameParentIds:
    """microcosm#1185: ids for frames built before microcosm#884."""

    def test_carried_frame_gains_the_ids_and_keeps_every_other_value(self) -> None:
        derived = with_us_eligibility_inputs(
            _us_frame(_with_cps_evidence(_plausible_rows())),
            seed=0,
            time_period=TIME_PERIOD,
        )
        carried_person = _carried(derived).table("person").copy()
        # A carried value that a raw re-derivation would overwrite.
        carried_person.loc[
            carried_person.index[_VETERAN_INDEX], "veterans_benefits"
        ] = 24_000.0
        carried = _replace_person(derived, carried_person)

        result = with_us_eligibility_inputs(carried, seed=0, time_period=TIME_PERIOD)
        person = result.table("person")

        for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS:
            assert person[column].dtype == np.int64
            assert person[column].tolist() == derived.table("person")[column].tolist()
        pd.testing.assert_frame_equal(
            person.drop(columns=list(US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS)),
            carried_person,
        )
        assert person["veterans_benefits"].iloc[_VETERAN_INDEX] == 24_000.0
        assert us_eligibility_inputs_signal_gate(result).passed
        # A second pass is the identity.
        assert with_us_eligibility_inputs(result, seed=0, time_period=TIME_PERIOD) is (
            result
        )

    def test_support_clones_resolve_inside_their_own_household(self) -> None:
        # A clone repeats its source's (PH_SEQ, A_LINENO); the frame's own
        # household id keeps each pointer inside its copy of the household.
        direct = with_us_eligibility_inputs(
            _us_frame(
                _with_disability_signal(
                    _with_cps_evidence([{}, {"PEPAR1": 1, "A_AGE": 8}])
                )
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        expanded = clone_us_frame_for_puf_support(direct)
        person = expanded.table("person")
        assert person.duplicated(["PH_SEQ", "A_LINENO"]).any()

        result = with_us_eligibility_inputs(
            _carried(expanded), seed=0, time_period=TIME_PERIOD
        )
        resolved = result.table("person")

        for column in US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS:
            assert resolved[column].tolist() == person[column].tolist()
        clone_column = support_clone_index_column("person")
        for clone_index in sorted(resolved[clone_column].unique()):
            arm = resolved[resolved[clone_column] == clone_index]
            child = arm[arm["A_LINENO"] == 2].iloc[0]
            parent = arm[arm["A_LINENO"] == 1].iloc[0]
            assert child["parent_1_id"] == parent["person_id"]

    def test_rows_without_cps_evidence_neither_point_nor_are_named(self) -> None:
        # ACS rows carry synthesized reference-person links under the PEPAR
        # names (acs_pums); acs_inputs reports them as unknown, and so does
        # this resolution.
        rows = [
            {"PERIDNUM": "cps-1", "PH_SEQ": 1, "A_LINENO": 1},
            {"PERIDNUM": "cps-2", "PH_SEQ": 1, "A_LINENO": 2, "PEPAR1": 1, "A_AGE": 8},
            {"PERIDNUM": None, "PH_SEQ": 2, "A_LINENO": 1},
            {"PERIDNUM": "", "PH_SEQ": 2, "A_LINENO": 2, "PEPAR1": 1, "A_AGE": 8},
        ]
        derived = with_us_eligibility_inputs(
            _us_frame(_with_disability_signal(rows)), seed=0, time_period=TIME_PERIOD
        )
        result = with_us_eligibility_inputs(
            _carried(derived), seed=0, time_period=TIME_PERIOD
        )
        person = result.table("person")

        assert person["parent_1_id"].tolist() == [
            0,
            person["person_id"].iloc[0],
            0,
            0,
            0,
        ]
        assert person["parent_2_id"].tolist() == [0, 0, 0, 0, 0]

    def test_carried_frame_with_large_household_ids_resolves_exactly(self) -> None:
        big = 2**53
        rows = _with_cps_evidence(
            [
                {"PH_SEQ": 1, "A_LINENO": 1, "person_household_id": big},
                {
                    "PH_SEQ": 1,
                    "A_LINENO": 2,
                    "PEPAR1": 1,
                    "A_AGE": 8,
                    "person_household_id": big,
                },
                # big + 1 is the same float64 as big; line 1 here must not
                # be confused with line 1 above.
                {"PH_SEQ": 2, "A_LINENO": 1, "person_household_id": big + 1},
                {
                    "PH_SEQ": 2,
                    "A_LINENO": 2,
                    "PEPAR1": 1,
                    "A_AGE": 8,
                    "person_household_id": big + 1,
                },
            ]
        )
        derived = with_us_eligibility_inputs(
            _us_frame(_with_disability_signal(rows)), seed=0, time_period=TIME_PERIOD
        )
        result = with_us_eligibility_inputs(
            _carried(derived), seed=0, time_period=TIME_PERIOD
        )
        person = result.table("person")

        assert person["parent_1_id"].iloc[1] == person["person_id"].iloc[0]
        assert person["parent_1_id"].iloc[3] == person["person_id"].iloc[2]

    def test_repeated_household_line_is_refused(self) -> None:
        derived = with_us_eligibility_inputs(
            _us_frame(
                _with_disability_signal(
                    _with_cps_evidence(
                        [
                            {"PH_SEQ": 1, "A_LINENO": 1},
                            {"PH_SEQ": 2, "A_LINENO": 1, "person_household_id": 1},
                        ]
                    )
                )
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        with pytest.raises(SourceRuntimeError, match="carried frame .* repeats line 1"):
            with_us_eligibility_inputs(
                _carried(derived), seed=0, time_period=TIME_PERIOD
            )

    def test_count_that_disagrees_with_the_pointers_is_refused(self) -> None:
        derived = with_us_eligibility_inputs(
            _us_frame(
                _with_disability_signal(
                    _with_cps_evidence([{}, {"PEPAR1": 1, "A_AGE": 8}])
                )
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = _carried(derived).table("person").copy()
        person.loc[person.index[0], "own_children_in_household"] = 2.0
        with pytest.raises(SourceRuntimeError, match="disagree"):
            with_us_eligibility_inputs(
                _replace_person(derived, person), seed=0, time_period=TIME_PERIOD
            )

    def test_existing_parent_ids_are_never_rewritten(self) -> None:
        derived = with_us_eligibility_inputs(
            _us_frame(
                _with_disability_signal(
                    _with_cps_evidence([{}, {"PEPAR1": 1, "A_AGE": 8}])
                )
            ),
            seed=0,
            time_period=TIME_PERIOD,
        )
        person = derived.table("person").copy()
        person["parent_1_id"] = 0
        zeroed = _replace_person(derived, person)
        assert (
            with_us_eligibility_inputs(zeroed, seed=0, time_period=TIME_PERIOD)
            is zeroed
        )

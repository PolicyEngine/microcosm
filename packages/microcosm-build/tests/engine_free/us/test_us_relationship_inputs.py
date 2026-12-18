"""Tests split from packages/microcosm-build/tests/test_us_relationship_inputs.py."""

# ruff: noqa: F403, F405
from test_support.microcosm_build.us_relationship_inputs import *


class TestManifestAndPlan:
    def test_stage_pins_exact_archived_derivations(self) -> None:
        spec = us_relationship_inputs_stage_spec()

        assert spec.stage == US_RELATIONSHIP_INPUTS_STAGE_NAME == "relationship_inputs"
        assert US_RELATIONSHIP_INPUTS_OUTPUT_COLUMNS == _OUTPUTS
        assert US_RELATIONSHIP_INPUTS_NONCONSTANT_PERSON_COLUMNS == _OUTPUTS
        assert US_RELATIONSHIP_INPUTS_REQUIRED_SOURCE_COLUMNS == (
            "PH_SEQ",
            "P_SEQ",
            "A_MARITL",
            "PERRP",
        )
        assert tuple(spec.outputs) == _OUTPUTS
        assert [operation.kind for operation in spec.operations] == [
            "read_table",
            "derive_relationship_inputs",
        ]
        assert "cps.py lines 1069-1075 and 1209-1221" in spec.notes
        assert "P_SEQ == 1" in spec.notes
        assert "A_MARITL == 6" in spec.notes
        assert "A_MARITL == 4" in spec.notes
        assert "PERRP in {43, 44, 46, 47}" in spec.notes
        assert "A missing PERRP is refused" in spec.notes

    def test_handler_and_plan_are_wired_before_puf_support(self) -> None:
        handlers = us_source_operation_handlers()
        assert (
            handlers["derive_relationship_inputs"]
            is derive_us_relationship_inputs_from_manifest
        )
        assert US_RELATIONSHIP_INPUTS_STAGE_NAME in US_DONORS
        assert US_STAGE_NAMES.index(US_RELATIONSHIP_INPUTS_STAGE_NAME) < (
            US_STAGE_NAMES.index(US_PUF_SUPPORT_STAGE_NAME)
        )


class TestDerivation:
    def test_maps_exact_asec_codes(self) -> None:
        source = _person(
            [
                {"PH_SEQ": 1, "P_SEQ": 1, "A_MARITL": 4, "PERRP": 40},
                {"PH_SEQ": 1, "P_SEQ": 2, "A_MARITL": 6, "PERRP": 43},
                {"PH_SEQ": 2, "P_SEQ": 1, "A_MARITL": 7, "PERRP": 41},
                {"PH_SEQ": 2, "P_SEQ": 2, "A_MARITL": 7, "PERRP": 44},
                {"PH_SEQ": 3, "P_SEQ": 1, "A_MARITL": 7, "PERRP": 40},
                {"PH_SEQ": 3, "P_SEQ": 2, "A_MARITL": 7, "PERRP": 46},
                {"PH_SEQ": 4, "P_SEQ": 1, "A_MARITL": 7, "PERRP": 41},
                {"PH_SEQ": 4, "P_SEQ": 2, "A_MARITL": 7, "PERRP": 47},
                {"PH_SEQ": 5, "P_SEQ": 1, "A_MARITL": 1, "PERRP": 40},
                {"PH_SEQ": 5, "P_SEQ": 2, "A_MARITL": 1, "PERRP": 42},
                {"PH_SEQ": 5, "P_SEQ": 3, "A_MARITL": 7, "PERRP": 55},
                {"PH_SEQ": 5, "P_SEQ": 4, "A_MARITL": 7, "PERRP": 54},
            ]
        )

        result = derive_us_relationship_inputs_from_manifest(source, _operation(), None)

        assert result[_HEAD].tolist() == [
            True, False, True, False, True, False, True, False,
            True, False, False, False,
        ]  # fmt: skip
        assert result[_SEPARATED].tolist() == [False, True] + [False] * 10
        assert result[_SURVIVING].tolist() == [True] + [False] * 11
        # 43, 44, 46, 47 are partners; a spouse (42) and housemates (54, 55)
        # are not. A_EXPRRP cannot tell them apart: in the pinned members its
        # 13 ("Partner/roommate") holds PERRP 44, 47 and 55, and its 12 holds
        # 43 and 46 along with 54, 56 and 58.
        assert result[_UNMARRIED_PARTNER].tolist() == [
            False, True, False, True, False, True, False, True,
            False, False, False, False,
        ]  # fmt: skip
        assert all(result[column].dtype == bool for column in _OUTPUTS)

    @pytest.mark.parametrize("missing", US_RELATIONSHIP_INPUTS_REQUIRED_SOURCE_COLUMNS)
    def test_missing_source_is_named(self, missing: str) -> None:
        source = _person([{}]).drop(columns=[missing])
        with pytest.raises(SourceRuntimeError, match=missing):
            derive_us_relationship_inputs_from_manifest(source, _operation(), None)

    @pytest.mark.parametrize(
        ("column", "value"),
        [
            ("PH_SEQ", np.nan),
            ("P_SEQ", 0),
            ("P_SEQ", 1.5),
            ("A_MARITL", 0),
            ("PERRP", np.nan),
            ("PERRP", 39),
            ("PERRP", 60),
            ("PERRP", 40.5),
        ],
    )
    def test_invalid_source_values_fail_closed(self, column: str, value: float) -> None:
        source = _person([{}, {}])
        source[column] = source[column].astype(float)
        source.loc[0, column] = value
        with pytest.raises(SourceRuntimeError, match=column):
            derive_us_relationship_inputs_from_manifest(source, _operation(), None)

    def test_requires_exactly_one_head_per_household(self) -> None:
        source = _person(
            [
                {"PH_SEQ": 1, "P_SEQ": 1},
                {"PH_SEQ": 1, "P_SEQ": 1},
            ]
        )
        with pytest.raises(SourceRuntimeError, match="exactly one P_SEQ == 1"):
            derive_us_relationship_inputs_from_manifest(source, _operation(), None)

    @pytest.mark.parametrize(
        ("rows", "bad_row"),
        [
            # The P_SEQ == 1 row is not a PERRP reference person.
            ([{"PH_SEQ": 1, "P_SEQ": 1, "PERRP": 48}], 0),
            # A PERRP reference person off the P_SEQ == 1 row.
            (
                [
                    {"PH_SEQ": 1, "P_SEQ": 1, "PERRP": 40},
                    {"PH_SEQ": 1, "P_SEQ": 2, "PERRP": 41},
                ],
                1,
            ),
        ],
    )
    def test_refuses_reference_person_disagreeing_with_p_seq(
        self, rows: list[dict[str, object]], bad_row: int
    ) -> None:
        with pytest.raises(SourceRuntimeError, match=rf"e\.g\. \[{bad_row}\]"):
            derive_us_relationship_inputs_from_manifest(
                _person(rows), _operation(), None
            )

    def test_refuses_two_unmarried_partners_in_one_household(self) -> None:
        source = _person(
            [
                {"PH_SEQ": 1, "P_SEQ": 1, "PERRP": 40},
                {"PH_SEQ": 1, "P_SEQ": 2, "PERRP": 43},
                {"PH_SEQ": 1, "P_SEQ": 3, "PERRP": 44},
                {"PH_SEQ": 2, "P_SEQ": 1, "PERRP": 41},
                {"PH_SEQ": 2, "P_SEQ": 2, "PERRP": 47},
            ]
        )
        with pytest.raises(
            SourceRuntimeError, match=r"at most one PERRP .* household\(s\): \[1\]"
        ):
            derive_us_relationship_inputs_from_manifest(source, _operation(), None)

    def test_support_clones_group_by_frame_household_not_raw_ph_seq(self) -> None:
        source = _person(
            [
                {"PH_SEQ": 1, "person_household_id": 10, "P_SEQ": 1},
                {"PH_SEQ": 1, "person_household_id": 10, "P_SEQ": 2, "PERRP": 44},
                {"PH_SEQ": 1, "person_household_id": 20, "P_SEQ": 1},
                {"PH_SEQ": 1, "person_household_id": 20, "P_SEQ": 2, "PERRP": 44},
            ]
        )
        result = derive_us_relationship_inputs_from_manifest(source, _operation(), None)
        assert result[_HEAD].tolist() == [True, False, True, False]
        # Two support clones of one ASEC household each keep one partner.
        assert result[_UNMARRIED_PARTNER].tolist() == [False, True, False, True]

    def test_rejects_wrong_operation_and_missing_table(self) -> None:
        with pytest.raises(SourceRuntimeError, match="unexpected operation"):
            derive_us_relationship_inputs_from_manifest(
                _person([{}]),
                SourceStageSpec.from_mapping(
                    {
                        "stage": "test",
                        "survey": "test",
                        "source": "https://example.com",
                        "grain": "person",
                        "operations": [{"kind": "derive"}],
                        "outputs": list(_OUTPUTS),
                    }
                ).operations[0],
                None,
            )
        with pytest.raises(SourceRuntimeError, match="person table"):
            derive_us_relationship_inputs_from_manifest(None, _operation(), None)


class TestFrameAndGate:
    def test_frame_integration_and_idempotence(self) -> None:
        frame = _frame(
            [
                {"PH_SEQ": 1, "P_SEQ": 1, "A_MARITL": 4},
                {"PH_SEQ": 1, "P_SEQ": 2, "A_MARITL": 6, "PERRP": 44},
                {"PH_SEQ": 2, "P_SEQ": 1, "A_MARITL": 7},
            ],
            weights=[2.0, 1.0],
        )
        result = with_us_relationship_inputs(frame, seed=0, time_period=2024)

        assert result.table("person")[_HEAD].tolist() == [True, False, True]
        assert result.table("person")[_UNMARRIED_PARTNER].tolist() == [
            False,
            True,
            False,
        ]
        assert with_us_relationship_inputs(result, seed=0, time_period=2024) is result

    def test_summary_and_gate_require_plausible_signal_and_one_head(self) -> None:
        rows: list[dict[str, object]] = []
        for household in range(1, 51):
            rows.extend(
                [
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 1,
                        "A_MARITL": 4 if household <= 5 else 7,
                    },
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 2,
                        "A_MARITL": 6 if household <= 2 else 7,
                        "PERRP": 43 if 3 <= household <= 5 else 48,
                    },
                ]
            )
        result = with_us_relationship_inputs(_frame(rows), seed=0, time_period=2024)

        summary = us_relationship_inputs_summary(result)
        assert summary["household_head_share"] == pytest.approx(0.5)
        assert summary["separated_share"] == pytest.approx(0.02)
        assert summary["surviving_spouse_share"] == pytest.approx(0.05)
        assert summary["unmarried_partner_share"] == pytest.approx(0.03)
        assert summary["households_without_exactly_one_head"] == 0
        assert summary["head_and_unmarried_partner"] == 0
        assert summary["households_with_more_than_one_unmarried_partner"] == 0
        assert us_relationship_inputs_signal_gate(result).passed

        person = result.table("person")
        person.loc[1, _HEAD] = True
        result = result.replace_tables(person=person)
        gate = us_relationship_inputs_signal_gate(result)
        assert not gate.passed
        assert any("exactly one" in failure for failure in gate.failures)

    def test_gate_rejects_partner_share_and_structure_violations(self) -> None:
        rows: list[dict[str, object]] = []
        for household in range(1, 51):
            rows.extend(
                [
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 1,
                        "A_MARITL": 4 if household <= 5 else 7,
                    },
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 2,
                        "A_MARITL": 6 if household <= 2 else 7,
                        "PERRP": 43 if 3 <= household <= 5 else 48,
                    },
                ]
            )
        result = with_us_relationship_inputs(_frame(rows), seed=0, time_period=2024)
        person = result.table("person")

        # Marking household 3's head (row 4) as a partner makes a head who is
        # also a partner and a household with two partners; both fail.
        person.loc[4, _UNMARRIED_PARTNER] = True
        result = result.replace_tables(person=person)
        gate = us_relationship_inputs_signal_gate(result)
        assert not gate.passed
        assert any("also marked as the unmarried" in f for f in gate.failures)
        assert any("more than one unmarried partner" in f for f in gate.failures)

        # Ten partners in 100 people is outside the 1-5% band.
        person[_UNMARRIED_PARTNER] = False
        person.loc[list(range(1, 20, 2)), _UNMARRIED_PARTNER] = True
        result = result.replace_tables(person=person)
        gate = us_relationship_inputs_signal_gate(result)
        assert not gate.passed
        assert gate.details["unmarried_partner_share"] == pytest.approx(0.10)
        assert any("unmarried-partner weighted share" in f for f in gate.failures)

    def test_gate_rejects_missing_output(self) -> None:
        gate = us_relationship_inputs_signal_gate(_frame([{}]))
        assert not gate.passed
        assert _HEAD in gate.details["missing"]

    def test_signal_and_gate_reject_null_or_non_boolean_partner_values(self) -> None:
        from microcosm.build.us_runtime.relationship_inputs import (
            _relationship_surface_carries_signal,
        )

        rows: list[dict[str, object]] = []
        for household in range(1, 51):
            rows.extend(
                [
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 1,
                        "A_MARITL": 4 if household <= 5 else 7,
                    },
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 2,
                        "A_MARITL": 6 if household <= 2 else 7,
                        "PERRP": 43 if 3 <= household <= 5 else 48,
                    },
                ]
            )
        result = with_us_relationship_inputs(_frame(rows), seed=0, time_period=2024)
        person = result.table("person")
        person[_UNMARRIED_PARTNER] = pd.Series(
            person[_UNMARRIED_PARTNER].tolist(), dtype=object
        )
        person.loc[0, _UNMARRIED_PARTNER] = None
        result = result.replace_tables(person=person)
        assert not _relationship_surface_carries_signal(result)
        gate = us_relationship_inputs_signal_gate(result)
        assert not gate.passed
        assert any("null value" in f for f in gate.failures)

        person[_UNMARRIED_PARTNER] = [int(v) for v in (result.table("person")[_HEAD])]
        result = result.replace_tables(person=person)
        assert not _relationship_surface_carries_signal(result)
        gate = us_relationship_inputs_signal_gate(result)
        assert not gate.passed
        assert any("Boolean values" in f for f in gate.failures)

        nullable_int = pd.Series(
            [1 if bool(v) else 0 for v in result.table("person")[_HEAD]],
            index=person.index,
            dtype="Int64",
        )
        nullable_int.iloc[0] = pd.NA
        person[_UNMARRIED_PARTNER] = nullable_int
        result = result.replace_tables(person=person)
        assert not _relationship_surface_carries_signal(result)
        gate = us_relationship_inputs_signal_gate(result)
        assert not gate.passed
        assert "invalid_output_columns" in gate.details
        assert gate.details["null_counts"][_UNMARRIED_PARTNER] == 1
        assert _UNMARRIED_PARTNER in gate.details["non_boolean_columns"]
        assert any("null value" in f for f in gate.failures)
        assert any("Boolean values" in f for f in gate.failures)

        categorical_bad = pd.Series(
            pd.Categorical(
                [False, "invalid", pd.NA] + [False] * (len(person) - 3),
                categories=[False, "invalid"],
            ),
            index=person.index,
        )
        person[_UNMARRIED_PARTNER] = categorical_bad
        result = result.replace_tables(person=person)
        assert not _relationship_surface_carries_signal(result)
        gate = us_relationship_inputs_signal_gate(result)
        assert not gate.passed
        assert "invalid_output_columns" in gate.details
        assert gate.details["null_counts"][_UNMARRIED_PARTNER] == 1
        assert _UNMARRIED_PARTNER in gate.details["non_boolean_columns"]
        assert any("null value" in f for f in gate.failures)
        assert any("Boolean values" in f for f in gate.failures)

    def test_gate_allows_verified_acs_gq_zero_head_and_rejects_unverified_or_partner_gq(
        self,
    ) -> None:
        from microcosm.frame import Frame

        rows: list[dict[str, object]] = []
        for household in range(1, 51):
            rows.extend(
                [
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 1,
                        "A_MARITL": 4 if household <= 5 else 7,
                    },
                    {
                        "PH_SEQ": household,
                        "P_SEQ": 2,
                        "A_MARITL": 6 if household <= 2 else 7,
                        "PERRP": 43 if 3 <= household <= 5 else 48,
                    },
                ]
            )
        rows.append({"PH_SEQ": 51, "P_SEQ": 1, "A_MARITL": 7, "PERRP": 40})
        base = with_us_relationship_inputs(_frame(rows), seed=0, time_period=2024)
        person = base.table("person").copy()
        gq_mask = person["PH_SEQ"] == 51
        person["RELSHIPP"] = np.nan
        person["A_EXPRRP"] = np.nan
        person["person_spine_source_id"] = np.arange(1, len(person) + 1, dtype=np.int64)
        person["person_source_id"] = np.arange(1, len(person) + 1, dtype=np.int64)
        person["person_support_channel"] = np.where(gq_mask, "acs", "asec")
        person["person_support_clone_index"] = np.zeros(len(person), dtype=np.int64)
        person["PERIDNUM"] = np.where(
            gq_mask, np.nan, np.arange(1, len(person) + 1, dtype=float)
        )
        person.loc[gq_mask, _HEAD] = False
        person.loc[gq_mask, "RELSHIPP"] = 37
        person.loc[gq_mask, "A_EXPRRP"] = 14
        household_table = base.table("household").copy()
        household_table["TYPEHUGQ"] = np.where(
            household_table["household_id"]
            == person.loc[gq_mask, "person_household_id"].iloc[0],
            2.0,
            np.nan,
        )
        gq_frame = Frame(
            {
                **{
                    e: base.table(e)
                    for e in base.entities
                    if e not in {"person", "household"}
                },
                "person": person,
                "household": household_table,
            },
            base.schema,
            {e: base.weights_for(e) for e in base.weighted_entities},
            base.strata,
        )

        gate = us_relationship_inputs_signal_gate(gq_frame)
        assert gate.passed
        assert gate.details["verified_acs_group_quarters_households"] == 1
        assert gate.details["households_without_exactly_one_head"] == 0

        # Non-ACS support channel disqualifies GQ verification and fails on head count 0.
        asec_channel_person = person.copy()
        asec_channel_person["person_support_channel"] = "asec"
        bad_channel = Frame(
            {
                **{e: gq_frame.table(e) for e in gq_frame.entities},
                "person": asec_channel_person,
            },
            gq_frame.schema,
            {e: gq_frame.weights_for(e) for e in gq_frame.weighted_entities},
            gq_frame.strata,
        )
        assert not us_relationship_inputs_signal_gate(bad_channel).passed

        # Non-GQ TYPEHUGQ == 1 disqualifies verification and fails on head count 0.
        non_gq_hh = household_table.copy()
        non_gq_hh["TYPEHUGQ"] = 1.0
        bad_type = Frame(
            {
                **{e: gq_frame.table(e) for e in gq_frame.entities},
                "household": non_gq_hh,
            },
            gq_frame.schema,
            {e: gq_frame.weights_for(e) for e in gq_frame.weighted_entities},
            gq_frame.strata,
        )
        assert not us_relationship_inputs_signal_gate(bad_type).passed

        # Verified GQ household carrying an unmarried partner fails.
        partner_gq = person.copy()
        partner_gq.loc[gq_mask, _UNMARRIED_PARTNER] = True
        bad_partner = Frame(
            {**{e: gq_frame.table(e) for e in gq_frame.entities}, "person": partner_gq},
            gq_frame.schema,
            {e: gq_frame.weights_for(e) for e in gq_frame.weighted_entities},
            gq_frame.strata,
        )
        bad_partner_gate = us_relationship_inputs_signal_gate(bad_partner)
        assert not bad_partner_gate.passed
        assert any(
            "group-quarters household(s) carry an unmarried" in f
            for f in bad_partner_gate.failures
        )


def test_shipped_household_head_neutralization_probe() -> None:
    probe = next(
        probe
        for probe in us_release_reform_coverage_probes()
        if probe.id == "household_head_childcare_cap_neutralization"
    )
    assert probe.neutralized_variable == _HEAD
    assert probe.binding_inputs == (_HEAD,)
    assert probe.budget_measure == "spm_unit_capped_work_childcare_expenses"
    assert probe.period == 2024
    assert probe.effect_direction == "baseline_minus_reform"
    assert probe.expected_sign == "negative"
    assert probe.min_abs_effect >= 1_000_000.0

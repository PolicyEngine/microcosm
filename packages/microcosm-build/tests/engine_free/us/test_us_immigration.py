"""US SSN-card-type / immigration-status stage tests (microcosm #225, #776)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.immigration as immigration_module
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.source_runtime import (
    SourceRuntimeConfig,
    SourceRuntimeError,
    run_source_stage,
)
from microcosm.build.us_runtime import (
    HUMANITARIAN_STATUS_CATEGORIES,
    IMMIGRATION_STATUS_VALUES,
    SSN_CARD_TYPE_VALUES,
    US_DONORS,
    US_IMMIGRATION_OUTPUT_COLUMNS,
    US_IMMIGRATION_OWNED_PERSON_COLUMNS,
    US_IMMIGRATION_STAGE_NAME,
    US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN,
    US_SOURCE_MANIFEST,
    US_STAGE_NAMES,
    HumanitarianDraw,
    ImmigrationControls,
    UndocumentedControls,
    bound_transferred_us_entry_clock,
    derive_us_immigration_status_from_manifest,
    reconcile_us_immigration_humanitarian_transfer,
    us_immigration_composition_gate,
    us_immigration_composition_summary,
    us_immigration_stage_spec,
    with_us_immigration_inputs,
)
from microcosm.build.us_runtime.immigration import (
    _asec_years_since_us_entry,
    _assign_ssn_card_codes,
    _controls_from_parameters,
    _derive_immigration_status,
    us_immigration_controls,
    us_immigration_humanitarian_draw_mask,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_HANDLERS = {"derive_immigration_status": derive_us_immigration_status_from_manifest}

TIME_PERIOD = 2024

_PAROLE_ORIGIN_KEYS = ("afghanistan", "ukraine", "nicaragua", "venezuela")
_TPS_ORIGIN_KEYS = (
    "venezuela",
    "el_salvador",
    "honduras",
    "nicaragua",
    "nepal",
    "other_designated",
)


def _humanitarian_block(
    *,
    paroled_one_year: dict[str, float] | None = None,
    refugee: float = 0.0,
    asylee: float = 0.0,
    deportation_withheld: float = 0.0,
    tps: dict[str, float] | None = None,
) -> dict:
    """Manifest-shaped humanitarian block; unnamed targets default to zero."""

    parole_targets = dict.fromkeys(_PAROLE_ORIGIN_KEYS, 0.0) | (paroled_one_year or {})
    tps_targets = dict.fromkeys(_TPS_ORIGIN_KEYS, 0.0) | (tps or {})
    return {
        "paroled_one_year": {
            origin: {
                "target": target,
                "source": f"https://example.com/parole/{origin}",
            }
            for origin, target in parole_targets.items()
        },
        "refugee": {"target": refugee, "source": "https://example.com/refugee"},
        "asylee": {"target": asylee, "source": "https://example.com/asylee"},
        "deportation_withheld": {
            "target": deportation_withheld,
            "source": "https://example.com/withheld",
        },
        "tps": {
            origin: {"target": target, "source": f"https://example.com/tps/{origin}"}
            for origin, target in tps_targets.items()
        },
    }


def _stage_spec(
    *,
    workers: float,
    students: float,
    anchor: float,
    humanitarian: dict | None = None,
) -> SourceStageSpec:
    return SourceStageSpec.from_mapping(
        {
            "stage": US_IMMIGRATION_STAGE_NAME,
            "survey": "test ASEC",
            "source": "https://example.com",
            "grain": "person",
            "operations": [
                {"kind": "read_table", "table": "person"},
                {
                    "kind": "derive_immigration_status",
                    "seed_from_build_config": True,
                    "time_period_from_build_config": True,
                    "undocumented_workers": {
                        "target": workers,
                        "source": "https://example.com/workers",
                    },
                    "undocumented_students": {
                        "target": students,
                        "source": "https://example.com/students",
                    },
                    "undocumented_population_anchor": {
                        "value": anchor,
                        "source": "https://example.com/population",
                    },
                    "humanitarian_status_stocks": (
                        humanitarian
                        if humanitarian is not None
                        else _humanitarian_block()
                    ),
                },
            ],
            "outputs": list(US_IMMIGRATION_OWNED_PERSON_COLUMNS),
        }
    )


def _person_table(rows: list[dict]) -> pd.DataFrame:
    """A raw-ASEC person table: baseline is a US-born citizen adult."""

    baseline = {
        "PRCITSHP": 1,
        "PEINUSYR": 0,
        "PENATVTY": 57,
        "A_AGE": 30,
        "A_MARITL": 7,
        "A_SPOUSE": 0,
        "A_HSCOL": 0,
        "A_LFSR": 7,
        "WSAL_VAL": 0.0,
        "SEMP_VAL": 0.0,
        "MCARE": 2,
        "CAID": 2,
        "IHSFLG": 2,
        "CHAMPVA": 2,
        "MIL": 2,
        "PEN_SC1": 0,
        "PEN_SC2": 0,
        "RESNSS1": 0,
        "RESNSS2": 0,
        "SS_YN": 2,
        "SSI_YN": 2,
        "PEIO1COW": 0,
        "A_MJOCC": 0,
        "PEAFEVER": 2,
        "SPM_CAPHOUSESUB": 0.0,
        "person_weight": 1.0,
    }
    records = []
    for index, row in enumerate(rows):
        record = dict(baseline)
        record.update(row)
        record.setdefault("person_id", index + 1)
        record.setdefault("person_household_id", index + 1)
        records.append(record)
    return pd.DataFrame(records)


def _noncitizen(**overrides) -> dict:
    """A non-citizen row with no legal-status indicators (PEINUSYR 24 = 2015
    arrival, so an adult's age at entry is over the DACA threshold)."""

    row = {"PRCITSHP": 5, "PEINUSYR": 24, "PENATVTY": 303}
    row.update(overrides)
    return row


def _run(
    person: pd.DataFrame,
    *,
    workers: float = 100.0,
    students: float = 100.0,
    anchor: float = 10.0,
    humanitarian: dict | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    return run_source_stage(
        _stage_spec(
            workers=workers,
            students=students,
            anchor=anchor,
            humanitarian=humanitarian,
        ),
        tables={"person": person},
        operation_handlers=_HANDLERS,
        config=SourceRuntimeConfig(seed=seed, target_year=TIME_PERIOD),
    )


class TestSSNCardAssignment:
    def test_citizens_keep_citizen_regardless_of_indicators(self) -> None:
        person = _person_table(
            [
                {"PRCITSHP": 1},
                {"PRCITSHP": 2, "CAID": 1},
                {"PRCITSHP": 3, "WSAL_VAL": 50_000.0},
                {"PRCITSHP": 4, "PEINUSYR": 24},
            ]
        )
        output = _run(person)
        assert (output["ssn_card_type"] == "CITIZEN").all()
        assert (output["immigration_status_str"] == "CITIZEN").all()

    @pytest.mark.parametrize(
        "indicator",
        [
            {"PEINUSYR": 5},  # pre-1982 IRCA cohort arrival
            {"MCARE": 1},
            {"CAID": 1},
            {"IHSFLG": 1},
            {"CHAMPVA": 1},
            {"MIL": 1},
            {"PEN_SC1": 3},
            {"RESNSS2": 2},
            {"SS_YN": 1},
            {"SSI_YN": 1},
            {"PEIO1COW": 2},
            {"A_MJOCC": 11},
            {"PEAFEVER": 1},
            {"SPM_CAPHOUSESUB": 1_000.0},
        ],
    )
    def test_legal_status_indicators_mark_other_non_citizen(
        self, indicator: dict
    ) -> None:
        output = _run(_person_table([_noncitizen(**indicator)]))
        assert output.loc[0, "ssn_card_type"] == "OTHER_NON_CITIZEN"

    def test_noncitizen_without_indicators_is_undocumented(self) -> None:
        output = _run(_person_table([_noncitizen()]))
        assert output.loc[0, "ssn_card_type"] == "NONE"
        assert output.loc[0, "immigration_status_str"] == "UNDOCUMENTED"

    def test_worker_spill_leaves_pew_unauthorized_labor_force_at_control(
        self,
    ) -> None:
        person = _person_table(
            [_noncitizen(A_LFSR=1, WSAL_VAL=10_000.0) for _ in range(10)]
            + [_noncitizen(), _noncitizen()]
        )
        output = _run(person, workers=4.0)
        workers = output["A_LFSR"].isin([1, 2, 3, 4])
        undocumented_workers = ((output["ssn_card_type"] == "NONE") & workers).sum()
        ead_workers = (
            (output["ssn_card_type"] == "NON_CITIZEN_VALID_EAD") & workers
        ).sum()
        assert undocumented_workers == 4
        assert ead_workers == 6
        # Non-workers are untouched by the worker spill.
        assert (output.loc[~workers, "ssn_card_type"] == "NONE").all()

    def test_worker_spill_uses_labor_force_status_not_prior_year_earnings(
        self,
    ) -> None:
        person = _person_table(
            [
                # Looking for work now, despite having no prior-year earnings.
                _noncitizen(A_LFSR=3),
                # Earned wages last year, but is now outside the labor force.
                _noncitizen(A_LFSR=7, WSAL_VAL=10_000.0),
            ]
        )
        output = _run(person, workers=0.001)
        assert output.loc[0, "ssn_card_type"] == "NON_CITIZEN_VALID_EAD"
        assert output.loc[1, "ssn_card_type"] == "NONE"

    def test_worker_control_retains_residual_cuban_haitian_ead_rows(self) -> None:
        person = _person_table(
            [
                _noncitizen(A_LFSR=1, PENATVTY=327, PEINUSYR=24),
                _noncitizen(A_LFSR=1, PENATVTY=332, PEINUSYR=24),
                *[_noncitizen(A_LFSR=1) for _ in range(8)],
            ]
        )
        output = _run(person, workers=4.0)
        labor_force = output["A_LFSR"].isin([1, 2, 3, 4])
        pew_unauthorized = output["immigration_status_str"].isin(
            [
                "UNDOCUMENTED",
                "DACA",
                "PAROLED_ONE_YEAR",
                "DEPORTATION_WITHHELD",
                "TPS",
            ]
        ) | (
            output["immigration_status_str"].eq("CUBAN_HAITIAN_ENTRANT")
            & output["ssn_card_type"].eq("NON_CITIZEN_VALID_EAD")
        )
        assert int((labor_force & pew_unauthorized).sum()) == 4

    def test_worker_control_uses_pew_age_16_labor_force_universe(self) -> None:
        person = _person_table(
            [
                _noncitizen(A_AGE=15, A_LFSR=1),
                _noncitizen(A_AGE=16, A_LFSR=3),
            ]
        )
        output = _run(person, workers=0.001)
        assert output.loc[0, "ssn_card_type"] == "NONE"
        assert output.loc[1, "ssn_card_type"] == "NON_CITIZEN_VALID_EAD"

    def test_invalid_labor_force_status_is_refused(self) -> None:
        with pytest.raises(SourceRuntimeError, match="A_LFSR"):
            _run(_person_table([_noncitizen(A_LFSR=6)]))

    def test_worker_control_counts_tps_before_spilling_residual_workers(
        self,
    ) -> None:
        person = _person_table(
            [
                _noncitizen(
                    PENATVTY=373,
                    PEINUSYR=24,
                    A_LFSR=1,
                ),
                _noncitizen(A_LFSR=1),
            ]
        )
        output = _run(
            person,
            workers=1.0,
            humanitarian=_humanitarian_block(tps={"venezuela": 1.0}),
        )
        assert output.loc[0, "immigration_status_str"] == "TPS"
        # Pew includes TPS holders in its unauthorized estimate. The TPS row
        # therefore exhausts the one-person labor-force control, so the other
        # residual worker must spill to EAD rather than remain undocumented.
        assert output.loc[1, "ssn_card_type"] == "NON_CITIZEN_VALID_EAD"
        assert output.loc[1, "immigration_status_str"] == ("LEGAL_PERMANENT_RESIDENT")

    @pytest.mark.parametrize("seed", range(6))
    def test_student_spill_exhausts_nonworkers_before_touching_a_worker(
        self, seed: int
    ) -> None:
        # Three residual students, control 2: a nonworking DACA-cohort row
        # (an EAD leaves it inside Pew's universe, so spilling it closes
        # nothing), a nonworking non-cohort row, and the only worker. The
        # corrective draw must take the nonworker: the worker pass cannot
        # restore a worker the student pass removed.
        person = _person_table(
            [
                _noncitizen(A_HSCOL=2, PEINUSYR=17, A_AGE=30),
                _noncitizen(A_HSCOL=2),
                _noncitizen(A_HSCOL=2, A_LFSR=1),
            ]
        )
        output = _run(person, students=2.0, workers=1.0, seed=seed)
        status = output["immigration_status_str"]
        in_pew_universe = status.isin(["UNDOCUMENTED", "DACA"])
        in_labor_force = output["A_LFSR"].isin([1, 2, 3, 4])
        assert int(in_pew_universe.sum()) == 2
        assert int((in_pew_universe & in_labor_force).sum()) == 1
        assert status.iloc[2] == "UNDOCUMENTED"

    def test_exact_student_closure_residue_never_spills_a_worker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Regression for 5a89fed1e. The student control 0.3 equals, in exact
        # arithmetic, the two working students' 0.1 + 0.2, so spilling the
        # one nonworking student (weight 1.0) closes the student excess
        # exactly. In binary floating point the recomputed remainder is
        # 0.1 + 0.2 - 0.3 = 5.6e-17 > 0; compared with zero, that residue
        # opened the second tier and spilled a worker the worker control
        # still needed.
        person = _person_table(
            [
                _noncitizen(A_HSCOL=2, person_weight=1.0),
                _noncitizen(A_HSCOL=2, A_LFSR=1, person_weight=0.1),
                _noncitizen(A_HSCOL=2, A_LFSR=1, person_weight=0.2),
            ]
        )
        assert float(np.asarray([0.1, 0.2]).sum()) - 0.3 > 0.0
        for seed in range(4):
            output = _run(person, students=0.3, workers=100.0, seed=seed)
            assert output["ssn_card_type"].tolist() == [
                "NON_CITIZEN_VALID_EAD",
                "NONE",
                "NONE",
            ], seed

        # Sensitivity: without the closure tolerance the same case spills a
        # worker, so the assertions above bind on the tolerance.
        monkeypatch.setattr(
            immigration_module, "_SPILL_CLOSURE_RELATIVE_TOLERANCE", 0.0
        )
        output = _run(person, students=0.3, workers=100.0, seed=0)
        assert output.loc[1:, "ssn_card_type"].eq("NON_CITIZEN_VALID_EAD").any()

    def test_below_control_counts_spill_nothing(self) -> None:
        person = _person_table(
            [_noncitizen(A_LFSR=1, WSAL_VAL=10_000.0), _noncitizen(A_HSCOL=2)]
        )
        output = _run(person, workers=50.0, students=50.0)
        assert (output["ssn_card_type"] == "NONE").all()

    def test_student_spill_leaves_undocumented_students_at_control(self) -> None:
        person = _person_table([_noncitizen(A_HSCOL=2) for _ in range(6)])
        output = _run(person, students=2.0)
        assert (output["ssn_card_type"] == "NONE").sum() == 2
        assert (output["ssn_card_type"] == "NON_CITIZEN_VALID_EAD").sum() == 4

    def test_weights_drive_the_spill_amounts(self) -> None:
        person = _person_table(
            [
                _noncitizen(A_LFSR=1, WSAL_VAL=10_000.0, person_weight=6.0),
                _noncitizen(A_LFSR=1, WSAL_VAL=10_000.0, person_weight=6.0),
            ]
        )
        output = _run(person, workers=6.0)
        assert set(output["ssn_card_type"]) == {"NON_CITIZEN_VALID_EAD", "NONE"}

    def test_indicator_holders_never_flip_to_undocumented(self) -> None:
        # The total Pew-defined unauthorized population is emergent: a short
        # count is never topped up from people with legal-status indicators.
        person = _person_table(
            [_noncitizen(), _noncitizen(CAID=1, person_household_id=1)]
        )
        output = _run(person, anchor=1_000_000.0)
        assert output.loc[1, "ssn_card_type"] == "OTHER_NON_CITIZEN"

    def test_prcitshp_outside_domain_raises(self) -> None:
        with pytest.raises(SourceRuntimeError, match="PRCITSHP"):
            _run(_person_table([{"PRCITSHP": 7}]))

    def test_2026_asec_peinusyr_29_is_in_the_domain(self) -> None:
        # The 2026 ASEC (income year 2025, in the default pool) codes
        # 2024-2026 arrivals as 29. A Medicaid-reporting arrival there is a
        # documented non-citizen like any other.
        output = _run(
            _person_table([_noncitizen(PEINUSYR=29, CAID=1, source_year=2025)])
        )
        assert output.loc[0, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"
        assert output.loc[0, "ssn_card_type"] == "OTHER_NON_CITIZEN"

    def test_peinusyr_past_the_2026_asec_domain_raises(self) -> None:
        with pytest.raises(SourceRuntimeError, match=r"PEINUSYR.*0\.\.29"):
            _run(_person_table([_noncitizen(PEINUSYR=30)]))

    def test_missing_required_column_raises(self) -> None:
        person = _person_table([_noncitizen()]).drop(columns=["PEINUSYR"])
        with pytest.raises(SourceRuntimeError, match="PEINUSYR"):
            _run(person)

    def test_missing_person_weight_raises(self) -> None:
        person = _person_table([_noncitizen()]).drop(columns=["person_weight"])
        with pytest.raises(SourceRuntimeError, match="person_weight"):
            _run(person)


class TestImmigrationStatusTags:
    def test_daca_statutory_cohort_among_ead_holders(self) -> None:
        # Arrived 2005 (code 19) aged 10 → age at entry < 16, now 29, EAD via
        # worker spill with a zero control.
        person = _person_table(
            [_noncitizen(PEINUSYR=19, A_AGE=29, A_LFSR=1, WSAL_VAL=20_000.0)]
        )
        output = _run(person, workers=0.001)
        assert output.loc[0, "ssn_card_type"] == "NON_CITIZEN_VALID_EAD"
        assert output.loc[0, "immigration_status_str"] == "DACA"

    def test_ead_outside_daca_cohort_is_lpr(self) -> None:
        # Arrived 2015 as an adult: fails the DACA arrival test.
        person = _person_table(
            [_noncitizen(PEINUSYR=24, A_AGE=40, A_LFSR=1, WSAL_VAL=20_000.0)]
        )
        output = _run(person, workers=0.001)
        assert output.loc[0, "ssn_card_type"] == "NON_CITIZEN_VALID_EAD"
        assert output.loc[0, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"

    def test_cuban_haitian_entrant_for_documented_noncitizens(self) -> None:
        person = _person_table(
            [
                _noncitizen(PENATVTY=327, CAID=1),
                _noncitizen(PENATVTY=332, PEINUSYR=5, MCARE=1),
            ]
        )
        output = _run(person)
        # Post-1980 arrival from Cuba qualifies; a pre-1980 arrival does not.
        assert output.loc[0, "immigration_status_str"] == "CUBAN_HAITIAN_ENTRANT"
        assert output.loc[1, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"

    def test_citizens_born_in_cuba_stay_citizen(self) -> None:
        person = _person_table([{"PRCITSHP": 4, "PENATVTY": 327, "PEINUSYR": 24}])
        output = _run(person)
        assert output.loc[0, "immigration_status_str"] == "CITIZEN"

    def test_undocumented_tag_matches_none_ssn_exactly(self) -> None:
        person = _person_table(
            [
                _noncitizen(),
                _noncitizen(CAID=1),
                _noncitizen(A_LFSR=1, WSAL_VAL=10_000.0),
                {"PRCITSHP": 1},
            ]
        )
        output = _run(person, workers=0.001)
        none_ssn = output["ssn_card_type"] == "NONE"
        undocumented = output["immigration_status_str"] == "UNDOCUMENTED"
        assert (none_ssn == undocumented).all()

    def test_emitted_values_stay_inside_engine_enum_domains(self) -> None:
        person = _person_table(
            [
                _noncitizen(**overrides)
                for overrides in (
                    {},
                    {"CAID": 1},
                    {"A_LFSR": 1, "WSAL_VAL": 10_000.0},
                    {"A_HSCOL": 2},
                    {"PENATVTY": 327},
                    {
                        "PEINUSYR": 19,
                        "A_AGE": 25,
                        "A_LFSR": 1,
                        "WSAL_VAL": 5_000.0,
                    },
                )
            ]
            + [{"PRCITSHP": 1}]
        )
        output = _run(person, workers=0.001, students=0.001)
        assert set(output["ssn_card_type"]) <= set(SSN_CARD_TYPE_VALUES)
        assert set(output["immigration_status_str"]) <= set(IMMIGRATION_STATUS_VALUES)


class TestHumanitarianDraws:
    def test_parole_draw_takes_documented_origin_cohort(self) -> None:
        person = _person_table(
            [
                # 2022-arrived Ukrainian reporting Medicaid: the U4U signature.
                _noncitizen(PENATVTY=164, PEINUSYR=28, CAID=1),
                # Same profile from a non-parole origin stays LPR.
                _noncitizen(PENATVTY=303, PEINUSYR=28, CAID=1),
            ]
        )
        output = _run(
            person,
            humanitarian=_humanitarian_block(paroled_one_year={"ukraine": 1.0}),
        )
        assert output.loc[0, "immigration_status_str"] == "PAROLED_ONE_YEAR"
        assert output.loc[0, "ssn_card_type"] == "OTHER_NON_CITIZEN"
        assert output.loc[1, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"

    def test_parole_origin_targets_do_not_cross(self) -> None:
        person = _person_table(
            [
                _noncitizen(PENATVTY=315, PEINUSYR=28, CAID=1),  # Nicaraguan
            ]
        )
        output = _run(
            person,
            humanitarian=_humanitarian_block(paroled_one_year={"ukraine": 5.0}),
        )
        assert output.loc[0, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"

    def test_parole_needs_recent_arrival(self) -> None:
        # A 2014-2015-arrived Ukrainian predates every parole program.
        person = _person_table([_noncitizen(PENATVTY=164, PEINUSYR=24, CAID=1)])
        output = _run(
            person,
            humanitarian=_humanitarian_block(paroled_one_year={"ukraine": 5.0}),
        )
        assert output.loc[0, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"

    def test_2026_asec_code_29_draws_only_programs_running_in_2024(self) -> None:
        # Code 29 is the 2026 ASEC's 2024-2026 bin: inside the U4U, CHNV and
        # FY2023-FY2024 refugee windows, after Operation Allies Welcome, the
        # FY2022-FY2024 asylum grants and every TPS residence date.
        def status_at_29(birth: int, **block) -> str:
            person = _person_table(
                [_noncitizen(PENATVTY=birth, PEINUSYR=29, CAID=1, source_year=2025)]
            )
            output = _run(person, humanitarian=_humanitarian_block(**block))
            return output.loc[0, "immigration_status_str"]

        drawn = "PAROLED_ONE_YEAR"
        assert status_at_29(164, paroled_one_year={"ukraine": 1.0}) == drawn
        assert status_at_29(315, paroled_one_year={"nicaragua": 1.0}) == drawn
        assert status_at_29(373, paroled_one_year={"venezuela": 1.0}) == drawn
        assert status_at_29(412, refugee=1.0) == "REFUGEE"
        kept = "LEGAL_PERMANENT_RESIDENT"
        assert status_at_29(200, paroled_one_year={"afghanistan": 1.0}) == kept
        assert status_at_29(207, asylee=1.0) == kept
        assert status_at_29(373, tps={"venezuela": 1.0}) == kept
        assert status_at_29(205, tps={"other_designated": 1.0}) == kept

    def test_u4u_rejects_2020_2021_ukrainian_arrivals(self) -> None:
        person = _person_table(
            [
                _noncitizen(PENATVTY=164, PEINUSYR=27, CAID=1),
                _noncitizen(PENATVTY=164, PEINUSYR=28, CAID=1),
            ]
        )
        output = _run(
            person,
            humanitarian=_humanitarian_block(paroled_one_year={"ukraine": 2.0}),
        )
        assert output["immigration_status_str"].tolist() == [
            "LEGAL_PERMANENT_RESIDENT",
            "PAROLED_ONE_YEAR",
        ]

        compatibility = _us_frame(
            [
                _noncitizen(
                    PENATVTY=164,
                    PEINUSYR=27,
                    ssn_card_type="OTHER_NON_CITIZEN",
                    immigration_status_str="PAROLED_ONE_YEAR",
                ),
                _noncitizen(
                    PENATVTY=164,
                    PEINUSYR=28,
                    ssn_card_type="OTHER_NON_CITIZEN",
                    immigration_status_str="PAROLED_ONE_YEAR",
                ),
            ]
        )
        draw = HumanitarianDraw(
            category="paroled_one_year",
            origin="ukraine",
            status="PAROLED_ONE_YEAR",
            target=1.0,
            source="https://example.com/u4u",
        )
        assert us_immigration_humanitarian_draw_mask(
            compatibility,
            draw,
            time_period=TIME_PERIOD,
        ).tolist() == [False, True]

        tables = {
            entity: compatibility.table(entity).copy()
            for entity in compatibility.entities
        }
        tables["person"] = tables["person"].drop(
            columns=["PRCITSHP", "PENATVTY", "PEINUSYR"]
        )
        tables["person"]["CIT"] = [5, 5]
        tables["person"]["POBP"] = [164, 164]
        tables["person"]["YOEP"] = [2021, 2022]
        acs_compatibility = Frame(
            tables,
            compatibility.schema,
            {
                entity: compatibility.weights_for(entity)
                for entity in compatibility.weighted_entities
            },
        )
        assert us_immigration_humanitarian_draw_mask(
            acs_compatibility,
            draw,
            time_period=TIME_PERIOD,
        ).tolist() == [False, True]

    def test_acs_venezuela_tps_includes_2023_designation_cohort(self) -> None:
        compatibility = _us_frame(
            [
                _noncitizen(
                    PENATVTY=373,
                    PEINUSYR=28,
                    ssn_card_type="NON_CITIZEN_VALID_EAD",
                    immigration_status_str=status,
                )
                for status in ("TPS", "TPS", "TPS", "PAROLED_ONE_YEAR")
            ]
        )
        tables = {
            entity: compatibility.table(entity).copy()
            for entity in compatibility.entities
        }
        person = tables["person"].drop(columns=["PRCITSHP", "PENATVTY", "PEINUSYR"])
        person["CIT"] = [5, 5, 5, 5]
        person["POBP"] = [373, 373, 373, 373]
        person["YOEP"] = [2021, 2023, 2024, 2023]
        tables["person"] = person
        frame = Frame(
            tables,
            compatibility.schema,
            {
                entity: compatibility.weights_for(entity)
                for entity in compatibility.weighted_entities
            },
        )
        tps = HumanitarianDraw(
            category="tps",
            origin="venezuela",
            status="TPS",
            target=1.0,
            source="https://example.com/venezuela-tps",
        )
        parole = HumanitarianDraw(
            category="paroled_one_year",
            origin="venezuela",
            status="PAROLED_ONE_YEAR",
            target=1.0,
            source="https://example.com/chnv",
        )

        assert us_immigration_humanitarian_draw_mask(
            frame,
            tps,
            time_period=TIME_PERIOD,
        ).tolist() == [True, True, False, False]
        assert us_immigration_humanitarian_draw_mask(
            frame,
            parole,
            time_period=TIME_PERIOD,
        ).tolist() == [False, False, False, True]

    @pytest.mark.parametrize(
        ("citizenship", "arrival_year"),
        (
            (4, np.nan),
            (5, np.nan),
            (4, 1899),
            (5, TIME_PERIOD + 1),
            (5, 2020.5),
        ),
    )
    def test_acs_foreign_born_arrival_evidence_fails_closed(
        self,
        citizenship: int,
        arrival_year: float,
    ) -> None:
        compatibility = _us_frame(
            [
                _noncitizen(
                    PENATVTY=373,
                    PEINUSYR=28,
                    ssn_card_type="NON_CITIZEN_VALID_EAD",
                    immigration_status_str="TPS",
                )
            ]
        )
        tables = {
            entity: compatibility.table(entity).copy()
            for entity in compatibility.entities
        }
        person = tables["person"].drop(columns=["PRCITSHP", "PENATVTY", "PEINUSYR"])
        person["CIT"] = [citizenship]
        person["POBP"] = [373]
        person["YOEP"] = [arrival_year]
        tables["person"] = person
        frame = Frame(
            tables,
            compatibility.schema,
            {
                entity: compatibility.weights_for(entity)
                for entity in compatibility.weighted_entities
            },
        )
        draw = HumanitarianDraw(
            category="tps",
            origin="venezuela",
            status="TPS",
            target=1.0,
            source="https://example.com/venezuela-tps",
        )

        with pytest.raises(
            SourceRuntimeError,
            match="ACS YOEP must be an integral 1900..time_period year",
        ):
            us_immigration_humanitarian_draw_mask(
                frame,
                draw,
                time_period=TIME_PERIOD,
            )

    @pytest.mark.parametrize(
        ("birth_country", "origin", "cutoff"),
        (
            (373, "venezuela", 2023),
            (312, "el_salvador", 2001),
            (314, "honduras", 1998),
            (315, "nicaragua", 1998),
            (229, "nepal", 2015),
            (205, "other_designated", 2024),
            (239, "other_designated", 2024),
            (248, "other_designated", 2024),
            (224, "other_designated", 2024),
            (407, "other_designated", 2023),
            (416, "other_designated", 2024),
            (448, "other_designated", 2024),
            (451, "other_designated", 2023),
        ),
    )
    def test_acs_tps_continuous_residence_cutoff(
        self,
        birth_country: int,
        origin: str,
        cutoff: int,
    ) -> None:
        compatibility = _us_frame(
            [
                _noncitizen(
                    PENATVTY=birth_country,
                    PEINUSYR=28,
                    A_AGE=70,
                    ssn_card_type="NON_CITIZEN_VALID_EAD",
                    immigration_status_str="TPS",
                ),
                _noncitizen(
                    PENATVTY=birth_country,
                    PEINUSYR=28,
                    A_AGE=70,
                    ssn_card_type="NON_CITIZEN_VALID_EAD",
                    immigration_status_str="TPS",
                ),
            ]
        )
        tables = {
            entity: compatibility.table(entity).copy()
            for entity in compatibility.entities
        }
        person = tables["person"].drop(columns=["PRCITSHP", "PENATVTY", "PEINUSYR"])
        person["CIT"] = [5, 5]
        person["POBP"] = [birth_country, birth_country]
        person["YOEP"] = [cutoff, cutoff + 1]
        tables["person"] = person
        frame = Frame(
            tables,
            compatibility.schema,
            {
                entity: compatibility.weights_for(entity)
                for entity in compatibility.weighted_entities
            },
        )
        draw = HumanitarianDraw(
            category="tps",
            origin=origin,
            status="TPS",
            target=1.0,
            source="https://example.com/tps-cutoff",
        )

        assert us_immigration_humanitarian_draw_mask(
            frame,
            draw,
            time_period=max(TIME_PERIOD, cutoff + 1),
        ).tolist() == [True, False]

    def test_refugee_draw_excludes_residual_pool(self) -> None:
        # A 2022-arrived Congolese person with no legal-status indicator is
        # not refugee-consistent (refugees carry immediate benefits access).
        person = _person_table(
            [
                _noncitizen(PENATVTY=412, PEINUSYR=28),
                _noncitizen(PENATVTY=412, PEINUSYR=28, CAID=1),
            ]
        )
        output = _run(person, humanitarian=_humanitarian_block(refugee=1.0))
        assert output.loc[0, "immigration_status_str"] == "UNDOCUMENTED"
        assert output.loc[1, "immigration_status_str"] == "REFUGEE"

    def test_asylee_draw_uses_backlog_window(self) -> None:
        person = _person_table(
            [
                # 2018-2019 arrival from China with Medicaid: grant-consistent.
                _noncitizen(PENATVTY=207, PEINUSYR=26, CAID=1),
                # 2004-2005 arrival predates the grant backlog window.
                _noncitizen(PENATVTY=207, PEINUSYR=19, CAID=1, A_AGE=50),
            ]
        )
        output = _run(person, humanitarian=_humanitarian_block(asylee=1.0))
        assert output.loc[0, "immigration_status_str"] == "ASYLEE"
        assert output.loc[1, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"

    def test_tps_residual_draw_flips_ssn_to_ead(self) -> None:
        person = _person_table([_noncitizen(PENATVTY=373, PEINUSYR=28)])
        output = _run(person, humanitarian=_humanitarian_block(tps={"venezuela": 1.0}))
        assert output.loc[0, "immigration_status_str"] == "TPS"
        assert output.loc[0, "ssn_card_type"] == "NON_CITIZEN_VALID_EAD"
        none_ssn = output["ssn_card_type"] == "NONE"
        undocumented = output["immigration_status_str"] == "UNDOCUMENTED"
        assert (none_ssn == undocumented).all()

    def test_tps_legacy_continuous_residence_window_binds(self) -> None:
        person = _person_table(
            [
                # Arrived 1996-1997: inside the El Salvador 2001 cutoff.
                _noncitizen(PENATVTY=312, PEINUSYR=15, CAID=1, A_AGE=55),
                # Arrived 2014-2015: cannot hold El Salvador TPS.
                _noncitizen(PENATVTY=312, PEINUSYR=24, CAID=1, A_AGE=40),
            ]
        )
        output = _run(
            person, humanitarian=_humanitarian_block(tps={"el_salvador": 5.0})
        )
        assert output.loc[0, "immigration_status_str"] == "TPS"
        assert output.loc[1, "immigration_status_str"] == "LEGAL_PERMANENT_RESIDENT"

    def test_daca_cohort_is_excluded_from_humanitarian_draws(self) -> None:
        # Arrived 2000-2001 aged ~7: the DACA statutory cohort. The worker
        # spill gives the EAD card and the DACA tag survives TPS targeting.
        person = _person_table(
            [
                _noncitizen(
                    PENATVTY=312,
                    PEINUSYR=17,
                    A_AGE=30,
                    A_LFSR=1,
                    WSAL_VAL=20_000.0,
                )
            ]
        )
        output = _run(
            person,
            workers=0.001,
            humanitarian=_humanitarian_block(tps={"el_salvador": 5.0}),
        )
        assert output.loc[0, "immigration_status_str"] == "DACA"

    def test_cuban_haitian_entrants_survive_humanitarian_targets(self) -> None:
        person = _person_table([_noncitizen(PENATVTY=327, PEINUSYR=28, CAID=1)])
        output = _run(
            person,
            humanitarian=_humanitarian_block(
                paroled_one_year={"venezuela": 5.0}, tps={"venezuela": 5.0}
            ),
        )
        assert output.loc[0, "immigration_status_str"] == "CUBAN_HAITIAN_ENTRANT"

    def test_draw_order_gives_parole_precedence_over_tps(self) -> None:
        person = _person_table([_noncitizen(PENATVTY=373, PEINUSYR=28, CAID=1)])
        both = _run(
            person,
            humanitarian=_humanitarian_block(
                paroled_one_year={"venezuela": 1.0}, tps={"venezuela": 1.0}
            ),
        )
        tps_only = _run(
            person, humanitarian=_humanitarian_block(tps={"venezuela": 1.0})
        )
        assert both.loc[0, "immigration_status_str"] == "PAROLED_ONE_YEAR"
        assert tps_only.loc[0, "immigration_status_str"] == "TPS"

    def test_draws_are_weight_targeted(self) -> None:
        person = _person_table(
            [
                _noncitizen(PENATVTY=164, PEINUSYR=28, CAID=1, person_weight=3.0),
                _noncitizen(PENATVTY=164, PEINUSYR=28, CAID=1, person_weight=3.0),
            ]
        )
        output = _run(
            person,
            humanitarian=_humanitarian_block(paroled_one_year={"ukraine": 3.0}),
        )
        statuses = sorted(output["immigration_status_str"])
        assert statuses == ["LEGAL_PERMANENT_RESIDENT", "PAROLED_ONE_YEAR"]

    def test_zero_targets_draw_nothing(self) -> None:
        person = _person_table(
            [
                _noncitizen(PENATVTY=164, PEINUSYR=28, CAID=1),
                _noncitizen(PENATVTY=373, PEINUSYR=28),
                _noncitizen(PENATVTY=412, PEINUSYR=28, CAID=1),
            ]
        )
        output = _run(person, humanitarian=_humanitarian_block())
        assert set(output["immigration_status_str"]) <= {
            "LEGAL_PERMANENT_RESIDENT",
            "UNDOCUMENTED",
        }

    def test_humanitarian_spill_interaction_preserves_worker_control(self) -> None:
        # TPS extraction removes a residual worker before the spill, so the
        # remaining undocumented workers still land on the control exactly.
        person = _person_table(
            [
                _noncitizen(
                    PENATVTY=373,
                    PEINUSYR=28,
                    A_LFSR=1,
                    WSAL_VAL=10_000.0,
                )
            ]
            + [_noncitizen(A_LFSR=1, WSAL_VAL=10_000.0) for _ in range(10)]
        )
        output = _run(
            person,
            workers=4.0,
            humanitarian=_humanitarian_block(tps={"venezuela": 1.0}),
        )
        workers = output["A_LFSR"].isin([1, 2, 3, 4])
        pew_workers = workers & output["immigration_status_str"].isin(
            [
                "UNDOCUMENTED",
                "DACA",
                "PAROLED_ONE_YEAR",
                "DEPORTATION_WITHHELD",
                "TPS",
            ]
        )
        assert output.loc[0, "immigration_status_str"] == "TPS"
        assert pew_workers.sum() == 4

    def test_missing_humanitarian_block_is_refused(self) -> None:
        spec_mapping = {
            "stage": US_IMMIGRATION_STAGE_NAME,
            "survey": "test",
            "source": "https://example.com",
            "grain": "person",
            "operations": [
                {"kind": "read_table", "table": "person"},
                {
                    "kind": "derive_immigration_status",
                    "seed_from_build_config": True,
                    "time_period_from_build_config": True,
                    "undocumented_workers": {
                        "target": 1,
                        "source": "https://example.com",
                    },
                    "undocumented_students": {
                        "target": 1,
                        "source": "https://example.com",
                    },
                    "undocumented_population_anchor": {
                        "value": 1,
                        "source": "https://example.com",
                    },
                },
            ],
            "outputs": list(US_IMMIGRATION_OUTPUT_COLUMNS),
        }
        with pytest.raises(SourceRuntimeError, match="humanitarian_status_stocks"):
            run_source_stage(
                SourceStageSpec.from_mapping(spec_mapping),
                tables={"person": _person_table([_noncitizen()])},
                operation_handlers=_HANDLERS,
                config=SourceRuntimeConfig(seed=0, target_year=TIME_PERIOD),
            )

    @pytest.mark.parametrize(
        "mutate, match",
        [
            (lambda block: block.pop("refugee"), "missing category"),
            (
                lambda block: block.__setitem__(
                    "mystery", {"target": 1, "source": "https://example.com"}
                ),
                "unsupported category",
            ),
            (
                lambda block: block["paroled_one_year"].pop("ukraine"),
                "missing origin",
            ),
            (
                lambda block: block["tps"].__setitem__(
                    "atlantis", {"target": 1, "source": "https://example.com"}
                ),
                "outside the stage's codebook table",
            ),
            (
                lambda block: block["refugee"].pop("source"),
                "source citation",
            ),
            (
                lambda block: block["refugee"].__setitem__("target", -1),
                "non-negative",
            ),
        ],
    )
    def test_malformed_humanitarian_blocks_are_refused(self, mutate, match) -> None:
        block = _humanitarian_block(refugee=1.0)
        mutate(block)
        with pytest.raises(SourceRuntimeError, match=match):
            _run(_person_table([_noncitizen()]), humanitarian=block)

    def test_humanitarian_clones_stay_consistent(self) -> None:
        rows = [
            _noncitizen(
                PENATVTY=164,
                PEINUSYR=28,
                CAID=1,
                person_id=index + 1,
                source_year=2024,
                source_person_id=f"P{index % 5}",
            )
            for index in range(10)
        ]
        output = _run(
            _person_table(rows),
            humanitarian=_humanitarian_block(paroled_one_year={"ukraine": 5.0}),
        )
        by_source = output.groupby("source_person_id")["immigration_status_str"]
        assert (by_source.nunique() == 1).all()


class TestDeterminism:
    def _worker_pool(self) -> pd.DataFrame:
        return _person_table(
            [_noncitizen(A_LFSR=1, WSAL_VAL=10_000.0) for _ in range(20)]
        )

    def test_partial_household_lineage_uses_complete_legacy_alternative(self) -> None:
        person = _person_table([_noncitizen(), _noncitizen()])
        person["source_year"] = [2024, 2024]
        person["source_household_id"] = [100, np.nan]
        person["source_person_id"] = [1, 2]

        partial_full = immigration_module._stable_person_draws(
            person,
            seed=17,
            salt="lineage-regression",
        )
        legacy_only = immigration_module._stable_person_draws(
            person.drop(columns="source_household_id"),
            seed=17,
            salt="lineage-regression",
        )

        np.testing.assert_array_equal(partial_full, legacy_only)

    def test_same_seed_is_bit_reproducible(self) -> None:
        first = _run(self._worker_pool(), workers=10.0, seed=7)
        second = _run(self._worker_pool(), workers=10.0, seed=7)
        pd.testing.assert_frame_equal(first, second)

    def test_different_seeds_select_different_ead_holders(self) -> None:
        first = _run(self._worker_pool(), workers=10.0, seed=0)
        second = _run(self._worker_pool(), workers=10.0, seed=1)
        assert not first["ssn_card_type"].equals(second["ssn_card_type"])

    def test_source_identity_keys_make_clones_consistent(self) -> None:
        rows = [
            _noncitizen(
                A_LFSR=1,
                WSAL_VAL=10_000.0,
                person_id=index + 1,
                source_year=2024,
                source_person_id=f"P{index % 10}",
            )
            for index in range(20)
        ]
        person = _person_table(rows)
        output = _run(person, workers=5.0)
        by_source = output.groupby("source_person_id")["ssn_card_type"].nunique()
        assert (by_source == 1).all()


class TestManifestStage:
    def test_packaged_stage_spec_loads(self) -> None:
        stage = us_immigration_stage_spec()
        assert stage.stage == US_IMMIGRATION_STAGE_NAME
        assert tuple(stage.outputs) == US_IMMIGRATION_OWNED_PERSON_COLUMNS
        kinds = [operation.kind for operation in stage.operations]
        assert kinds == ["read_table", "derive_immigration_status"]

    def test_stage_is_in_plan_and_donor_graph(self) -> None:
        assert US_IMMIGRATION_STAGE_NAME in US_STAGE_NAMES
        assert US_IMMIGRATION_STAGE_NAME in US_DONORS
        assert US_IMMIGRATION_STAGE_NAME in US_SOURCE_MANIFEST.stage_map()

    def test_manifest_controls_carry_citations(self) -> None:
        stage = us_immigration_stage_spec()
        derive = stage.operations[1]
        for key, value_key in (
            ("undocumented_workers", "target"),
            ("undocumented_students", "target"),
            ("undocumented_population_anchor", "value"),
        ):
            block = derive.parameters[key]
            assert float(block[value_key]) > 0
            assert str(block["source"]).startswith("https://")

    def test_manifest_humanitarian_stocks_carry_citations(self) -> None:
        humanitarian = (
            us_immigration_stage_spec()
            .operations[1]
            .parameters["humanitarian_status_stocks"]
        )
        assert set(humanitarian) == set(HUMANITARIAN_STATUS_CATEGORIES)
        flat_blocks = {
            "refugee": humanitarian["refugee"],
            "asylee": humanitarian["asylee"],
            "deportation_withheld": humanitarian["deportation_withheld"],
            **{
                f"paroled_one_year:{origin}": block
                for origin, block in humanitarian["paroled_one_year"].items()
            },
            **{f"tps:{origin}": block for origin, block in humanitarian["tps"].items()},
        }
        assert set(humanitarian["paroled_one_year"]) == set(_PAROLE_ORIGIN_KEYS)
        assert set(humanitarian["tps"]) == set(_TPS_ORIGIN_KEYS)
        for label, block in flat_blocks.items():
            assert float(block["target"]) >= 0, label
            assert str(block["source"]).startswith("https://"), label
        assert humanitarian["refugee"] == {
            "target": 160_000,
            "source": (
                "https://ohss.dhs.gov/topics/immigration/refugees/"
                "annual-flow-report/fy-24-refugees-flow-report"
            ),
        }
        assert humanitarian["asylee"] == {
            "target": 155_000,
            "source": (
                "https://ohss.dhs.gov/topics/immigration/asylees/"
                "annual-flow-report/fy24-asylees-flow-report"
            ),
        }
        # The withheld stock is an explicit cited zero (no published stock);
        # every other category carries a positive stock.
        assert float(humanitarian["deportation_withheld"]["target"]) == 0
        positive = [
            label
            for label, block in flat_blocks.items()
            if label != "deportation_withheld"
        ]
        assert all(float(flat_blocks[label]["target"]) > 0 for label in positive)

    def test_unexpected_parameter_is_refused(self) -> None:
        spec = SourceStageSpec.from_mapping(
            {
                "stage": US_IMMIGRATION_STAGE_NAME,
                "survey": "test",
                "source": "https://example.com",
                "grain": "person",
                "operations": [
                    {"kind": "read_table", "table": "person"},
                    {
                        "kind": "derive_immigration_status",
                        "seed_from_build_config": True,
                        "time_period_from_build_config": True,
                        "mystery_knob": 1,
                        "undocumented_workers": {
                            "target": 1,
                            "source": "https://example.com",
                        },
                        "undocumented_students": {
                            "target": 1,
                            "source": "https://example.com",
                        },
                        "undocumented_population_anchor": {
                            "value": 1,
                            "source": "https://example.com",
                        },
                    },
                ],
                "outputs": list(US_IMMIGRATION_OUTPUT_COLUMNS),
            }
        )
        with pytest.raises(SourceRuntimeError, match="mystery_knob"):
            run_source_stage(
                spec,
                tables={"person": _person_table([_noncitizen()])},
                operation_handlers=_HANDLERS,
                config=SourceRuntimeConfig(seed=0, target_year=TIME_PERIOD),
            )

    def test_control_without_citation_is_refused(self) -> None:
        spec = SourceStageSpec.from_mapping(
            {
                "stage": US_IMMIGRATION_STAGE_NAME,
                "survey": "test",
                "source": "https://example.com",
                "grain": "person",
                "operations": [
                    {"kind": "read_table", "table": "person"},
                    {
                        "kind": "derive_immigration_status",
                        "seed_from_build_config": True,
                        "time_period_from_build_config": True,
                        "undocumented_workers": {"target": 1},
                        "undocumented_students": {
                            "target": 1,
                            "source": "https://example.com",
                        },
                        "undocumented_population_anchor": {
                            "value": 1,
                            "source": "https://example.com",
                        },
                    },
                ],
                "outputs": list(US_IMMIGRATION_OUTPUT_COLUMNS),
            }
        )
        with pytest.raises(SourceRuntimeError, match="source citation"):
            run_source_stage(
                spec,
                tables={"person": _person_table([_noncitizen()])},
                operation_handlers=_HANDLERS,
                config=SourceRuntimeConfig(seed=0, target_year=TIME_PERIOD),
            )


def _us_frame(
    person_rows: list[dict],
    *,
    household_weights: list[float] | None = None,
) -> Frame:
    person = _person_table(person_rows).drop(columns=["person_weight"])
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


class TestFrameIntegration:
    def test_with_us_immigration_inputs_writes_both_columns(self) -> None:
        # Production manifest controls are in persons; weight each household
        # at 1M persons so the Pew-scale controls bind sensibly.
        rows = (
            [{"PRCITSHP": 1} for _ in range(93)]
            + [_noncitizen(CAID=1) for _ in range(2)]
            + [_noncitizen(A_LFSR=1, WSAL_VAL=10_000.0) for _ in range(12)]
            + [_noncitizen() for _ in range(5)]
        )
        frame = _us_frame(rows, household_weights=[1e6] * len(rows))
        result = with_us_immigration_inputs(frame, seed=0, time_period=TIME_PERIOD)
        person = result.table("person")
        for column in US_IMMIGRATION_OUTPUT_COLUMNS:
            assert column in person.columns
        assert set(person["ssn_card_type"]) <= set(SSN_CARD_TYPE_VALUES)
        assert (person.loc[person["PRCITSHP"] == 1, "ssn_card_type"] == "CITIZEN").all()
        # 12M weighted unauthorized workers against the 9.7M Pew control:
        # some spill to EAD, the rest stay undocumented.
        assert (person["ssn_card_type"] == "NON_CITIZEN_VALID_EAD").any()
        assert (person["ssn_card_type"] == "NONE").any()

    def test_idempotent_when_columns_already_present(self) -> None:
        rows = [{"PRCITSHP": 1}, _noncitizen()]
        frame = _us_frame(rows)
        first = with_us_immigration_inputs(frame, seed=0, time_period=TIME_PERIOD)
        second = with_us_immigration_inputs(first, seed=99, time_period=TIME_PERIOD)
        pd.testing.assert_frame_equal(first.table("person"), second.table("person"))

    def test_partial_surface_is_refused(self) -> None:
        frame = _us_frame([{"PRCITSHP": 1, "ssn_card_type": "CITIZEN"}])
        with pytest.raises(ValueError, match="partial"):
            with_us_immigration_inputs(frame, seed=0, time_period=TIME_PERIOD)

    def test_missing_raw_columns_raise_loudly(self) -> None:
        frame = _us_frame([{"PRCITSHP": 1}])
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        tables["person"] = tables["person"].drop(columns=["PRCITSHP"])
        stripped = Frame(
            tables,
            frame.schema,
            {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        )
        with pytest.raises(SourceRuntimeError, match="PRCITSHP"):
            with_us_immigration_inputs(stripped, seed=0, time_period=TIME_PERIOD)


#: One person per case: the raw row, the controls that settle it, the card the
#: stage assigns, the status, and the card a base or release carries.
_CARD_BY_STATUS_CASES = {
    "green card holder": (
        _noncitizen(CAID=1),
        {},
        ("OTHER_NON_CITIZEN", "LEGAL_PERMANENT_RESIDENT", "NON_CITIZEN_VALID_EAD"),
    ),
    # Arrived 2005 aged 10: inside the DACA cohort, but a green card holder.
    "green card holder who came young": (
        _noncitizen(CAID=1, PEINUSYR=19, A_AGE=29),
        {},
        ("OTHER_NON_CITIZEN", "LEGAL_PERMANENT_RESIDENT", "NON_CITIZEN_VALID_EAD"),
    ),
    "refugee": (
        _noncitizen(CAID=1, PENATVTY=412, PEINUSYR=28),
        {"humanitarian": _humanitarian_block(refugee=1.0)},
        ("OTHER_NON_CITIZEN", "REFUGEE", "NON_CITIZEN_VALID_EAD"),
    ),
    "asylee": (
        _noncitizen(CAID=1, PENATVTY=207, PEINUSYR=26),
        {"humanitarian": _humanitarian_block(asylee=1.0)},
        ("OTHER_NON_CITIZEN", "ASYLEE", "NON_CITIZEN_VALID_EAD"),
    ),
    "deportation withheld": (
        _noncitizen(CAID=1),
        {"humanitarian": _humanitarian_block(deportation_withheld=1.0)},
        ("OTHER_NON_CITIZEN", "DEPORTATION_WITHHELD", "NON_CITIZEN_VALID_EAD"),
    ),
    "documented TPS holder": (
        _noncitizen(CAID=1, PENATVTY=373),
        {"humanitarian": _humanitarian_block(tps={"venezuela": 1.0})},
        ("OTHER_NON_CITIZEN", "TPS", "NON_CITIZEN_VALID_EAD"),
    ),
    "TPS holder from the residual pool": (
        _noncitizen(PENATVTY=373),
        {"humanitarian": _humanitarian_block(tps={"venezuela": 1.0})},
        ("NON_CITIZEN_VALID_EAD", "TPS", "NON_CITIZEN_VALID_EAD"),
    ),
    "Cuban entrant": (
        _noncitizen(CAID=1, PENATVTY=327),
        {},
        ("OTHER_NON_CITIZEN", "CUBAN_HAITIAN_ENTRANT", "OTHER_NON_CITIZEN"),
    ),
    "Cuban entrant with a permit": (
        _noncitizen(PENATVTY=327, A_LFSR=1),
        {"workers": 0.001},
        ("NON_CITIZEN_VALID_EAD", "CUBAN_HAITIAN_ENTRANT", "NON_CITIZEN_VALID_EAD"),
    ),
    "documented parolee": (
        _noncitizen(CAID=1, PENATVTY=164, PEINUSYR=28),
        {"humanitarian": _humanitarian_block(paroled_one_year={"ukraine": 1.0})},
        ("OTHER_NON_CITIZEN", "PAROLED_ONE_YEAR", "OTHER_NON_CITIZEN"),
    ),
    "parolee with a permit": (
        _noncitizen(PENATVTY=164, PEINUSYR=28),
        {"humanitarian": _humanitarian_block(paroled_one_year={"ukraine": 1.0})},
        ("NON_CITIZEN_VALID_EAD", "PAROLED_ONE_YEAR", "NON_CITIZEN_VALID_EAD"),
    ),
    "worker with a permit": (
        _noncitizen(A_LFSR=1),
        {"workers": 0.001},
        ("NON_CITIZEN_VALID_EAD", "LEGAL_PERMANENT_RESIDENT", "NON_CITIZEN_VALID_EAD"),
    ),
    "DACA recipient": (
        _noncitizen(A_LFSR=1, PEINUSYR=19, A_AGE=29),
        {"workers": 0.001},
        ("NON_CITIZEN_VALID_EAD", "DACA", "NON_CITIZEN_VALID_EAD"),
    ),
    "undocumented": (
        _noncitizen(),
        {},
        ("NONE", "UNDOCUMENTED", "NONE"),
    ),
    "US-born citizen": ({"PRCITSHP": 1}, {}, ("CITIZEN", "CITIZEN", "CITIZEN")),
    "naturalized citizen": (
        {"PRCITSHP": 4, "PEINUSYR": 24, "PENATVTY": 303},
        {},
        ("CITIZEN", "CITIZEN", "CITIZEN"),
    ),
}

#: Statuses whose holders may work because of the status itself, copied from
#: policyengine-us#12889 (commit 46b079323b), the values since 1990-11-29 in
#: ``parameters/gov/dhs/immigration/work_authorized_status.yaml``. The pinned
#: engine has no such list; ``test_us_immigration_card_rules.py`` compares the
#: two as soon as the engine has one.
_MAY_WORK = (
    "LEGAL_PERMANENT_RESIDENT",
    "REFUGEE",
    "ASYLEE",
    "DEPORTATION_WITHHELD",
    "CONDITIONAL_ENTRANT",
    "COFA_RESIDENT",
    "TPS",
)
#: The engine's statuses that this stage gives nobody: two on the list, and two
#: whose holders, some or all, have to apply for permission to work.
_NEVER_GIVEN = (
    "CONDITIONAL_ENTRANT",
    "COFA_RESIDENT",
    "T_STATUS_OR_PRIMA_FACIE_APPLICATION",
    "QUALIFIED_BATTERED_NONCITIZEN",
)


class TestCardFollowsStatus:
    """The last step: a status that allows work gives the permit card's value."""

    @staticmethod
    def _stage(monkeypatch: pytest.MonkeyPatch, **controls) -> None:
        settings = {"workers": 100.0, "students": 100.0, "anchor": 10.0} | controls
        monkeypatch.setattr(
            immigration_module,
            "us_immigration_stage_spec",
            lambda: _stage_spec(**settings),
        )

    @pytest.mark.parametrize("name", _CARD_BY_STATUS_CASES)
    def test_each_kind_of_person_gets_the_card_the_rules_need(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row, controls, (assigned, status, written) = _CARD_BY_STATUS_CASES[name]
        self._stage(monkeypatch, **controls)
        frame = _us_frame([row])

        donor = with_us_immigration_inputs(
            frame, seed=0, time_period=TIME_PERIOD, feeds_acs_transfer=True
        ).table("person")
        base = with_us_immigration_inputs(frame, seed=0, time_period=TIME_PERIOD).table(
            "person"
        )

        columns = list(US_IMMIGRATION_OUTPUT_COLUMNS)
        assert donor.loc[0, columns].tolist() == [assigned, status]
        assert base.loc[0, columns].tolist() == [written, status]
        pd.testing.assert_frame_equal(
            base.drop(columns="ssn_card_type"), donor.drop(columns="ssn_card_type")
        )
        assert base["ssn_card_type"].dtype == donor["ssn_card_type"].dtype

    def test_a_base_with_stored_labels_keeps_them(self) -> None:
        """A base labelled before this step keeps ``OTHER_NON_CITIZEN``: the
        release tool passes stored labels through and never rewrites them."""

        frame = _us_frame(
            [
                _noncitizen(
                    ssn_card_type="OTHER_NON_CITIZEN",
                    immigration_status_str="LEGAL_PERMANENT_RESIDENT",
                )
            ]
        )
        assert (
            with_us_immigration_inputs(frame, seed=0, time_period=TIME_PERIOD) is frame
        )

    def test_the_cases_cover_every_status_and_every_card(self) -> None:
        expected = [case[2] for case in _CARD_BY_STATUS_CASES.values()]
        assert {status for _, status, _ in expected} == set(IMMIGRATION_STATUS_VALUES)
        assert {card for card, _, _ in expected} == set(SSN_CARD_TYPE_VALUES)

    def test_the_statuses_that_allow_work_are_the_engines_list(self) -> None:
        assert immigration_module._WORK_AUTHORIZED_STATUS_VALUES == _MAY_WORK
        assert not set(_NEVER_GIVEN) & set(IMMIGRATION_STATUS_VALUES)

    @pytest.mark.parametrize("status", (*IMMIGRATION_STATUS_VALUES, *_NEVER_GIVEN))
    @pytest.mark.parametrize("card", SSN_CARD_TYPE_VALUES)
    def test_only_the_refused_card_on_a_status_that_allows_work_changes(
        self, card: str, status: str
    ) -> None:
        cards = np.asarray([card], dtype=object)
        statuses = np.asarray([status], dtype=object)
        written = immigration_module._ssn_card_type_by_status(cards, statuses)
        changes = card == "OTHER_NON_CITIZEN" and status in _MAY_WORK
        assert written.tolist() == ["NON_CITIZEN_VALID_EAD" if changes else card]
        assert (cards.tolist(), statuses.tolist()) == ([card], [status])

    @pytest.mark.parametrize(
        ("status", "category", "row"),
        [
            ("REFUGEE", "refugee", {"PENATVTY": 412, "PEINUSYR": 28}),
            ("ASYLEE", "asylee", {"PENATVTY": 207, "PEINUSYR": 26}),
            ("DEPORTATION_WITHHELD", "deportation_withheld", {"PEINUSYR": 24}),
            ("TPS", "tps", {"PENATVTY": 373, "PEINUSYR": 24}),
        ],
    )
    def test_the_stock_targets_count_people_whose_card_followed_their_status(
        self, status: str, category: str, row: dict
    ) -> None:
        """The first reader, ``_humanitarian_emitted_mask``: the calibration's
        stock targets and the gate's bands count the same people either way."""

        frame = _us_frame(
            [
                _noncitizen(**row, ssn_card_type=card, immigration_status_str=label)
                for card in ("OTHER_NON_CITIZEN", "NON_CITIZEN_VALID_EAD")
                for label in (status, "LEGAL_PERMANENT_RESIDENT")
            ]
        )
        (draw,) = [
            draw
            for draw in _humanitarian_draws(**{category: 1.0})
            if draw.category == category
        ]
        mask = us_immigration_humanitarian_draw_mask(
            frame, draw, time_period=TIME_PERIOD
        )
        assert mask.tolist() == [True, False, True, False]

    def test_the_gate_knows_a_green_card_holder_who_came_young(self) -> None:
        """The second reader, the gate's DACA test. A green card holder who came
        young carries the permit card's value and isn't a DACA recipient; a DACA
        label outside the cohort is still refused."""

        young = {"PEINUSYR": 19, "A_AGE": 29}
        labels = {
            "ssn_card_type": "NON_CITIZEN_VALID_EAD",
            "immigration_status_str": "LEGAL_PERMANENT_RESIDENT",
        }
        frame = _composition_frame(other=25, humanitarian={"DACA": 5})
        rows = frame.table("person").drop(
            columns=[c for c in frame.table("person") if c.startswith("person_")]
        )
        holders = rows.index[rows["ssn_card_type"] == "OTHER_NON_CITIZEN"]
        rows.loc[holders, list(labels)] = list(labels.values())
        rows.loc[holders, list(young)] = list(young.values())

        gate = us_immigration_composition_gate(
            _us_frame(rows.to_dict("records")),
            time_period=TIME_PERIOD,
            controls=_plausible_controls(),
        )
        assert gate.passed, gate.failures
        cohort = gate.details["evidence_derived_status_compatibility"]
        assert (cohort["daca_rows"], cohort["invalid_rows"]) == (5, 0)

        rows.loc[rows["immigration_status_str"] == "DACA", "A_AGE"] = 60
        refused = us_immigration_composition_gate(
            _us_frame(rows.to_dict("records")),
            time_period=TIME_PERIOD,
            controls=_plausible_controls(),
        )
        assert refused.failures == (
            "5 person(s) violate the source-aware Cuban/Haitian entrant or DACA "
            "cohort contract.",
        )

    def test_a_transferred_permit_holder_who_came_young_becomes_daca(self) -> None:
        """The ACS transfer finds its DACA recipients by the card, so the
        reading that the checks use must not reach it: read that way, a permit
        card on a not yet settled status is a green card and nobody is DACA."""

        person = pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "CIT": [5, 5, 5],
                "POBP": [303, 303, 303],
                "YOEP": [2005, 2005, 2015],
                "age": [29.0, 29.0, 40.0],
                "ssn_card_type": [
                    "NON_CITIZEN_VALID_EAD",
                    "OTHER_NON_CITIZEN",
                    "NON_CITIZEN_VALID_EAD",
                ],
                "immigration_status_str": ["LEGAL_PERMANENT_RESIDENT"] * 3,
            }
        )
        result, receipt = reconcile_us_immigration_humanitarian_transfer(
            person,
            weights=np.ones(3),
            mutable_rows=np.ones(3, dtype=bool),
            seed=0,
            time_period=TIME_PERIOD,
            controls=_plausible_controls(),
        )
        assert result["immigration_status_str"].tolist() == [
            "DACA",
            "LEGAL_PERMANENT_RESIDENT",
            "LEGAL_PERMANENT_RESIDENT",
        ]
        assert result["ssn_card_type"].tolist() == person["ssn_card_type"].tolist()
        assert receipt["special_status_assignments"] == 1

    def test_the_transfer_refuses_donors_whose_card_followed_their_status(
        self,
    ) -> None:
        """Why the pool's ASEC rows keep the stage's cards: with the permit
        card's value a green card holder who came young breaks the transfer's
        DACA contract, and with the stage's own card the transfer accepts it."""

        def reconcile(card: str) -> pd.DataFrame:
            person = _person_table(
                [
                    _noncitizen(
                        CAID=1,
                        PEINUSYR=19,
                        A_AGE=29,
                        ssn_card_type=card,
                        immigration_status_str="LEGAL_PERMANENT_RESIDENT",
                    )
                ]
            )
            return reconcile_us_immigration_humanitarian_transfer(
                person,
                weights=np.ones(1),
                mutable_rows=np.zeros(1, dtype=bool),
                seed=0,
                time_period=TIME_PERIOD,
                controls=_plausible_controls(),
            )[0]

        kept = reconcile("OTHER_NON_CITIZEN")
        assert kept["ssn_card_type"].tolist() == ["OTHER_NON_CITIZEN"]
        with pytest.raises(ValueError, match="DACA cohort invariants; invalid_rows=1"):
            reconcile("NON_CITIZEN_VALID_EAD")


def _humanitarian_draws(**targets: float) -> tuple[HumanitarianDraw, ...]:
    """Zero-target draw per category, overridden by keyword (national sums)."""

    status_by_category = {
        "paroled_one_year": "PAROLED_ONE_YEAR",
        "refugee": "REFUGEE",
        "asylee": "ASYLEE",
        "deportation_withheld": "DEPORTATION_WITHHELD",
        "tps": "TPS",
    }
    return tuple(
        HumanitarianDraw(
            category=category,
            origin=None,
            status=status_by_category[category],
            target=float(targets.get(category, 0.0)),
            source=f"https://example.com/{category}",
        )
        for category in HUMANITARIAN_STATUS_CATEGORIES
    )


def _plausible_controls(**humanitarian_targets: float) -> ImmigrationControls:
    return ImmigrationControls(
        undocumented=UndocumentedControls(
            workers=20.0,
            students=5.0,
            population_anchor=30.0,
            sources={
                "undocumented_workers": "https://example.com/workers",
                "undocumented_students": "https://example.com/students",
                "undocumented_population_anchor": "https://example.com/population",
            },
        ),
        humanitarian=_humanitarian_draws(**humanitarian_targets),
    )


def _composition_frame(
    *,
    citizens: int = 930,
    other: int = 30,
    ead: int = 10,
    none: int = 30,
    humanitarian: dict[str, int] | None = None,
) -> Frame:
    rows: list[dict] = []
    values: list[tuple[str, str]] = (
        [("CITIZEN", "CITIZEN")] * citizens
        + [("OTHER_NON_CITIZEN", "LEGAL_PERMANENT_RESIDENT")] * other
        + [("NON_CITIZEN_VALID_EAD", "LEGAL_PERMANENT_RESIDENT")] * ead
        + [("NONE", "UNDOCUMENTED")] * none
        + [
            (
                ("NON_CITIZEN_VALID_EAD" if status == "DACA" else "OTHER_NON_CITIZEN"),
                status,
            )
            for status, count in (humanitarian or {}).items()
            for _ in range(count)
        ]
    )
    evidence_by_status = {
        "PAROLED_ONE_YEAR": {"PENATVTY": 164, "PEINUSYR": 28},
        "REFUGEE": {"PENATVTY": 412, "PEINUSYR": 28},
        "ASYLEE": {"PENATVTY": 207, "PEINUSYR": 26},
        "DEPORTATION_WITHHELD": {"PENATVTY": 303, "PEINUSYR": 24},
        "TPS": {"PENATVTY": 373, "PEINUSYR": 24},
        "DACA": {"PENATVTY": 303, "PEINUSYR": 19, "A_AGE": 29},
    }
    for ssn, status in values:
        rows.append(
            {
                "PRCITSHP": 1 if ssn == "CITIZEN" else 5,
                "ssn_card_type": ssn,
                "immigration_status_str": status,
                **evidence_by_status.get(status, {}),
            }
        )
    return _us_frame(rows)


class TestCompositionGate:
    def test_passes_on_plausible_composition(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(),
            controls=_plausible_controls(),
        )
        assert gate.passed, gate.failures

    def test_gate_rederives_the_daca_cohort_at_the_stage_period(self) -> None:
        # Regression for 5a89fed1e: the gate re-derived cohort evidence at a
        # hard-coded 2024. A worker who arrived in 2007 (PEINUSYR 20, the
        # 2006-2007 bin) and is 33 entered at 16 when measured in 2024,
        # outside the DACA cohort ("arrived by 2007 before age 16"), but at
        # 15 when measured in 2025, inside it. The residual worker spill
        # gives the row an EAD at either period.
        rows = (
            [{"PRCITSHP": 1} for _ in range(90)]
            + [_noncitizen() for _ in range(9)]
            + [_noncitizen(PEINUSYR=20, A_AGE=33, A_LFSR=1)]
        )
        controls = ImmigrationControls(
            undocumented=UndocumentedControls(
                workers=0.5,
                students=100.0,
                population_anchor=10.0,
                sources=_plausible_controls().undocumented.sources,
            ),
            humanitarian=_humanitarian_draws(),
        )

        def stage_frame(period: int) -> Frame:
            output = run_source_stage(
                _stage_spec(workers=0.5, students=100.0, anchor=10.0),
                tables={"person": _person_table(rows)},
                operation_handlers=_HANDLERS,
                config=SourceRuntimeConfig(seed=0, target_year=period),
            )
            return _us_frame(output.drop(columns=["person_weight"]).to_dict("records"))

        by_period = {period: stage_frame(period) for period in (2024, 2025)}
        labels = {
            period: frame.table("person").iloc[-1][list(US_IMMIGRATION_OUTPUT_COLUMNS)]
            for period, frame in by_period.items()
        }
        assert labels[2024].tolist() == [
            "NON_CITIZEN_VALID_EAD",
            "LEGAL_PERMANENT_RESIDENT",
        ]
        assert labels[2025].tolist() == ["NON_CITIZEN_VALID_EAD", "DACA"]

        cohort_failure = (
            "1 person(s) violate the source-aware Cuban/Haitian entrant or DACA "
            "cohort contract."
        )
        for stage_period, frame in by_period.items():
            for gate_period in (2024, 2025):
                gate = us_immigration_composition_gate(
                    frame, time_period=gate_period, controls=controls
                )
                invalid = gate.details["evidence_derived_status_compatibility"][
                    "invalid_rows"
                ]
                if (stage_period, gate_period) == (2025, 2024):
                    # A DACA label on a row outside the gate's cohort.
                    assert gate.failures == (cohort_failure,)
                    assert invalid == 1
                else:
                    # At 2025 the row labelled in 2024 belongs in the cohort,
                    # but a green card holder with the permit card's value is
                    # what every green card holder looks like once the card
                    # follows the status, so the gate can't tell.
                    assert gate.passed, (stage_period, gate_period, gate.failures)
                    assert invalid == 0

    def test_fails_when_columns_missing(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_us_frame([{"PRCITSHP": 1}]),
            controls=_plausible_controls(),
        )
        assert not gate.passed
        assert any("missing person column" in failure for failure in gate.failures)

    def test_fails_on_the_225_failure_mode_all_citizens(self) -> None:
        rows = [
            {
                "PRCITSHP": 1,
                "ssn_card_type": "CITIZEN",
                "immigration_status_str": "CITIZEN",
            }
            for _ in range(50)
        ]
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_us_frame(rows),
            controls=_plausible_controls(),
        )
        assert not gate.passed
        assert any("constant" in failure for failure in gate.failures)

    def test_fails_on_values_outside_engine_enum_domain(self) -> None:
        frame = _composition_frame()
        person = frame.table("person")
        person.loc[0, "ssn_card_type"] = "5"
        frame = frame.replace_tables(person=person)
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD, frame=frame, controls=_plausible_controls()
        )
        assert not gate.passed
        assert any("enum domain" in failure for failure in gate.failures)

    def test_fails_when_columns_disagree_about_citizenship(self) -> None:
        frame = _composition_frame()
        person = frame.table("person")
        person.loc[0, "immigration_status_str"] = "LEGAL_PERMANENT_RESIDENT"
        frame = frame.replace_tables(person=person)
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD, frame=frame, controls=_plausible_controls()
        )
        assert not gate.passed
        assert any("citizenship" in failure for failure in gate.failures)

    def test_fails_when_undocumented_far_from_anchor(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(citizens=930, other=48, ead=10, none=2),
            controls=_plausible_controls(),
        )
        assert not gate.passed
        assert any("anchor" in failure for failure in gate.failures)
        assert all("weighted share" not in failure for failure in gate.failures)

    def test_fails_when_non_citizen_share_implausible(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(citizens=40, other=20, ead=20, none=20),
            controls=ImmigrationControls(
                undocumented=UndocumentedControls(
                    workers=8.0,
                    students=1.0,
                    population_anchor=20.0,
                    sources=_plausible_controls().undocumented.sources,
                ),
                humanitarian=_humanitarian_draws(),
            ),
        )
        assert not gate.passed
        assert any("non-citizen weighted share" in failure for failure in gate.failures)

    def test_gate_reads_packaged_controls_by_default(self) -> None:
        packaged = us_immigration_controls()
        assert packaged.undocumented.workers == 9_700_000
        assert packaged.humanitarian_target("refugee") == 160_000
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD, frame=_us_frame([{"PRCITSHP": 1}])
        )
        assert not gate.passed
        controls = gate.details["controls"]
        assert controls["undocumented_workers"] == 9_700_000
        assert controls["undocumented_population_anchor"] == 14_000_000
        stocks = controls["humanitarian_status_stocks"]
        assert stocks["paroled_one_year:afghanistan"]["target"] == 73_566
        assert stocks["refugee"] == {
            "target": 160_000.0,
            "source": (
                "https://ohss.dhs.gov/topics/immigration/refugees/"
                "annual-flow-report/fy-24-refugees-flow-report"
            ),
        }
        assert stocks["asylee"] == {
            "target": 155_000.0,
            "source": (
                "https://ohss.dhs.gov/topics/immigration/asylees/"
                "annual-flow-report/fy24-asylees-flow-report"
            ),
        }
        assert stocks["tps:venezuela"]["target"] == 605_015
        assert stocks["deportation_withheld"]["target"] == 0

    def test_gate_passes_with_in_band_humanitarian_masses(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(humanitarian={"REFUGEE": 4, "TPS": 6}),
            controls=_plausible_controls(refugee=4.0, tps=6.0),
        )
        assert gate.passed, gate.failures
        achieved = gate.details["humanitarian_achieved"]
        assert achieved["refugee"]["population"] == 4.0
        assert achieved["refugee"]["relative"] == 1.0
        assert achieved["tps"]["target"] == 6.0

    def test_gate_counts_temporary_protections_in_pew_population(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(
                none=10,
                humanitarian={"DACA": 5, "PAROLED_ONE_YEAR": 10, "TPS": 10},
            ),
            controls=_plausible_controls(paroled_one_year=10.0, tps=10.0),
        )
        assert gate.passed, gate.failures
        assert gate.details["pew_unauthorized_population"] == 35.0

    def test_gate_counts_only_residual_ead_cuban_haitian_entrants(self) -> None:
        frame = _composition_frame()
        person = frame.table("person")
        ead_row = person.index[person["ssn_card_type"].eq("NON_CITIZEN_VALID_EAD")][0]
        documented_row = person.index[person["ssn_card_type"].eq("OTHER_NON_CITIZEN")][
            0
        ]
        for row in (ead_row, documented_row):
            person.loc[row, "immigration_status_str"] = "CUBAN_HAITIAN_ENTRANT"
            person.loc[row, "PENATVTY"] = 327
            person.loc[row, "PEINUSYR"] = 24
        frame = frame.replace_tables(person=person)

        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=frame,
            controls=_plausible_controls(),
        )
        assert gate.passed, gate.failures
        assert gate.details["pew_unauthorized_population"] == 31.0
        assert gate.details["pew_unauthorized_paired_status"] == {
            "immigration_status_str": "CUBAN_HAITIAN_ENTRANT",
            "ssn_card_type": "NON_CITIZEN_VALID_EAD",
        }

    def test_gate_excludes_refugees_and_asylees_from_pew_population(self) -> None:
        controls = ImmigrationControls(
            undocumented=UndocumentedControls(
                workers=20.0,
                students=5.0,
                population_anchor=10.0,
                sources=_plausible_controls().undocumented.sources,
            ),
            humanitarian=_humanitarian_draws(refugee=10.0, asylee=10.0),
        )
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(
                none=10,
                humanitarian={"REFUGEE": 10, "ASYLEE": 10},
            ),
            controls=controls,
        )
        assert gate.passed, gate.failures
        assert gate.details["pew_unauthorized_population"] == 10.0

    def test_gate_fails_when_humanitarian_category_collapses(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(),
            controls=_plausible_controls(refugee=4.0),
        )
        assert not gate.passed
        assert any(
            "REFUGEE" in failure and "degenerate" in failure
            for failure in gate.failures
        )

    def test_gate_fails_when_explicit_zero_category_emits(self) -> None:
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(humanitarian={"DEPORTATION_WITHHELD": 2}),
            controls=_plausible_controls(),
        )
        assert not gate.passed
        assert any("explicit zero target" in failure for failure in gate.failures)

    def test_gate_accepts_saturated_draws_inside_band(self) -> None:
        # The ASEC undercovers 2022-24 arrivals; a draw that saturates at
        # roughly three-quarters of its admin target stays inside the band.
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(humanitarian={"PAROLED_ONE_YEAR": 3}),
            controls=_plausible_controls(paroled_one_year=4.0),
        )
        assert gate.passed, gate.failures

    def test_gate_checks_per_origin_draws_not_only_category_total(self) -> None:
        source = "https://example.com/parole"
        controls = ImmigrationControls(
            undocumented=_plausible_controls().undocumented,
            humanitarian=(
                HumanitarianDraw(
                    category="paroled_one_year",
                    origin="afghanistan",
                    status="PAROLED_ONE_YEAR",
                    target=1.0,
                    source=source,
                ),
                HumanitarianDraw(
                    category="paroled_one_year",
                    origin="ukraine",
                    status="PAROLED_ONE_YEAR",
                    target=1.0,
                    source=source,
                ),
            ),
        )
        # Both rows carry Ukraine evidence. The category total is exactly two,
        # but the per-origin targets are a zero/two redistribution.
        gate = us_immigration_composition_gate(
            time_period=TIME_PERIOD,
            frame=_composition_frame(humanitarian={"PAROLED_ONE_YEAR": 2}),
            controls=controls,
        )
        assert not gate.passed
        assert any(
            "paroled_one_year:afghanistan" in failure for failure in gate.failures
        )
        assert any("paroled_one_year:ukraine" in failure for failure in gate.failures)

    def test_summary_reports_weighted_composition(self) -> None:
        summary = us_immigration_composition_summary(
            _composition_frame(citizens=3, other=1, ead=0, none=1)
        )
        ssn = summary["ssn_card_type"]
        assert ssn["population"]["CITIZEN"] == 3.0
        assert ssn["population"]["NONE"] == 1.0
        assert summary["person_population"] == 5.0


def test_exact_year_parole_windows_close_when_their_program_closed() -> None:
    # Operation Allies Welcome paroled Afghans who arrived in 2021 and 2022, so
    # an exact-year (ACS YOEP) row is its candidate only in those years.
    # Uniting for Ukraine began in 2022 and has no last year.
    years = [2020.0, 2021.0, 2022.0, 2023.0, 2024.0]
    person = pd.DataFrame(
        {
            "CIT": [5.0] * 10,
            "POBP": [200.0] * 5 + [164.0] * 5,
            "YOEP": years * 2,
            "age": [30.0] * 10,
        }
    )
    profile = immigration_module._source_aware_immigration_profile(
        person, time_period=2024
    )
    draws = {
        draw.label: draw
        for draw in immigration_module.us_immigration_controls().humanitarian
    }

    def candidates(label: str) -> list[bool]:
        return immigration_module._humanitarian_draw_candidates(
            draws[label],
            ssn_codes=np.full(len(person), 3),
            profile=profile,
        ).tolist()

    assert candidates("paroled_one_year:afghanistan") == [
        *(False, True, True, False, False),
        *([False] * 5),
    ]
    assert candidates("paroled_one_year:ukraine") == [
        *([False] * 5),
        *(False, False, True, True, True),
    ]


YEARS = US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN


def _clock(
    rows: list[dict],
    *,
    seed: int = 0,
    time_period: int = TIME_PERIOD,
) -> np.ndarray:
    """``years_since_us_entry`` of raw ASEC rows (US-born citizen baseline)."""

    return _asec_years_since_us_entry(
        _person_table(rows), seed=seed, time_period=time_period
    )


def _foreign_born_cohort(
    code: int,
    *,
    income_year: int,
    size: int = 400,
    age: int = 40,
    citizenship: int = 5,
) -> list[dict]:
    """``size`` distinct source persons sharing one PEINUSYR band."""

    return [
        _noncitizen(
            PRCITSHP=citizenship,
            PEINUSYR=code,
            A_AGE=age,
            source_year=income_year,
            source_person_id=f"P{index}",
        )
        for index in range(size)
    ]


class TestEntryClockBands:
    """PEINUSYR band -> arrival-year interval, per ASEC data dictionary."""

    @pytest.mark.parametrize(
        ("code", "first", "last"),
        [
            (2, 1950, 1959),
            (3, 1960, 1964),
            (7, 1980, 1981),
            (8, 1982, 1983),
            (19, 2004, 2005),
            (24, 2014, 2015),
            (26, 2018, 2019),
        ],
    )
    @pytest.mark.parametrize("income_year", [2022, 2023, 2024, 2025])
    def test_fixed_bands_are_the_codebook_interval_in_every_vintage(
        self, code: int, first: int, last: int, income_year: int
    ) -> None:
        years = _clock(_foreign_born_cohort(code, income_year=income_year, age=80))
        arrival = TIME_PERIOD - years
        assert set(arrival.tolist()) == set(range(first, last + 1))

    @pytest.mark.parametrize(
        ("income_year", "code", "first", "last"),
        [
            # cpsmar23.pdf (income 2022): 27 = 2020-2023, the top code.
            (2022, 27, 2020, 2023),
            # cpsmar24.pdf (income 2023): 27 = 2020-2021, 28 = 2022-2024.
            (2023, 27, 2020, 2021),
            (2023, 28, 2022, 2024),
            # cpsmar25.pdf (income 2024): 28 widens to 2022-2025.
            (2024, 27, 2020, 2021),
            (2024, 28, 2022, 2025),
            # cpsmar26.pdf (income 2025): 28 = 2022-2023, new 29 = 2024-2026.
            (2025, 27, 2020, 2021),
            (2025, 28, 2022, 2023),
            (2025, 29, 2024, 2026),
        ],
    )
    def test_top_codes_follow_each_vintages_own_codebook(
        self, income_year: int, code: int, first: int, last: int
    ) -> None:
        # Read the arrival year against a late period so no draw is clipped.
        period = 2030
        years = _clock(
            _foreign_born_cohort(code, income_year=income_year),
            time_period=period,
        )
        assert set((period - years).tolist()) == set(range(first, last + 1))

    def test_years_are_period_minus_arrival_clipped_at_zero(self) -> None:
        # ASEC 2026 code 29 (2024-2026) read against a 2024 period: arrivals
        # after the period are the most recent arrivals, zero years.
        years = _clock(_foreign_born_cohort(29, income_year=2025))
        assert set(years.tolist()) == {0.0}
        assert years.dtype == np.float64

    def test_open_before_1950_band_is_bounded_by_birth_year(self) -> None:
        # Aged 80 at the ASEC 2024 interview: born 1943 or 1944, so arrived
        # 1943-1949.
        years = _clock(_foreign_born_cohort(1, income_year=2023, age=80))
        assert set((TIME_PERIOD - years).tolist()) == set(range(1943, 1950))

    def test_band_is_bounded_below_by_birth_year(self) -> None:
        # Aged 0 at the ASEC 2024 interview: born 2023 or 2024, so not 2022.
        years = _clock(_foreign_born_cohort(28, income_year=2023, age=0))
        assert set((TIME_PERIOD - years).tolist()) == {2023, 2024}

    def test_an_age_contradicting_the_band_takes_the_bands_last_year(self) -> None:
        # Aged 1 at the ASEC 2026 interview (born 2024-2025) but reporting
        # 2022-2023: the reported band wins, at its latest year.
        years = _clock(_foreign_born_cohort(28, income_year=2025, age=1, size=20))
        assert set((TIME_PERIOD - years).tolist()) == {2023}

    def test_frame_without_source_year_reads_the_periods_income_year(self) -> None:
        # No source_year: one ASEC file of the period's income year. With a
        # 2024 period that is the 2025 survey, whose code 28 is 2022-2025.
        rows = [_noncitizen(PEINUSYR=28, person_id=index + 1) for index in range(400)]
        years = _clock(rows)
        assert set((TIME_PERIOD - years).tolist()) == {2022, 2023, 2024}
        assert set(years.tolist()) == {0.0, 1.0, 2.0}

    @pytest.mark.parametrize(
        ("row", "match"),
        [
            # NIU code 0 on a foreign-born person.
            ({"PEINUSYR": 0, "source_year": 2024}, "PEINUSYR"),
            # Code 29 does not exist in ASEC 2025 (income 2024).
            ({"PEINUSYR": 29, "source_year": 2024}, r"\(2025, 29\)"),
            # Income 2026 (ASEC 2027) has no reviewed codebook yet.
            ({"PEINUSYR": 24, "source_year": 2026}, r"\(2027, 24\)"),
            ({"PEINUSYR": 24, "source_year": np.nan}, "source_year"),
        ],
    )
    def test_unreviewed_codes_and_vintages_are_refused(
        self, row: dict, match: str
    ) -> None:
        with pytest.raises(SourceRuntimeError, match=match):
            _clock([_noncitizen(source_person_id="P1", **row)])

    def test_naturalized_citizens_get_the_entry_clock(self) -> None:
        years = _clock(_foreign_born_cohort(24, income_year=2023, citizenship=4))
        assert set(years.tolist()) == {9.0, 10.0}


class TestEntryClockStraddleRule:
    def test_a_band_straddling_five_years_lands_on_both_sides(self) -> None:
        # In 2025, code 27 (2020-2021) is 4 or 5 years: the band straddles the
        # five-year bar, and a midpoint would put it wholly on one side.
        years = _clock(
            _foreign_born_cohort(27, income_year=2024, size=1_000),
            time_period=2025,
        )
        assert set(years.tolist()) == {4.0, 5.0}
        assert 0.45 < float((years >= 5).mean()) < 0.55

    def test_2024_period_puts_no_two_year_band_across_five(self) -> None:
        clear = _clock(_foreign_born_cohort(26, income_year=2023))
        barred = _clock(_foreign_born_cohort(27, income_year=2023))
        assert set(clear.tolist()) == {5.0, 6.0}
        assert set(barred.tolist()) == {3.0, 4.0}

    def test_wide_top_band_straddles_the_one_year_window(self) -> None:
        # ASEC 2025 code 28 (2022-2025) in 2024: 0, 1 or 2 years.
        years = _clock(_foreign_born_cohort(28, income_year=2024, size=1_000))
        assert set(years.tolist()) == {0.0, 1.0, 2.0}

    def test_draws_are_seeded_and_bit_reproducible(self) -> None:
        cohort = _foreign_born_cohort(27, income_year=2024, size=200)
        first = _clock(cohort, seed=3, time_period=2025)
        np.testing.assert_array_equal(first, _clock(cohort, seed=3, time_period=2025))
        assert not np.array_equal(first, _clock(cohort, seed=4, time_period=2025))

    def test_support_clones_share_one_entry_year(self) -> None:
        rows = [
            _noncitizen(
                PEINUSYR=27,
                source_year=2024,
                source_person_id=f"P{index % 25}",
                person_id=index + 1,
            )
            for index in range(100)
        ]
        person = _person_table(rows)
        person[YEARS] = _asec_years_since_us_entry(person, seed=0, time_period=2025)
        assert (person.groupby("source_person_id")[YEARS].nunique() == 1).all()

    def test_entry_clock_keeps_its_key_when_status_draws_use_household(self) -> None:
        rows = _foreign_born_cohort(27, income_year=2024, size=100)
        with_households = [
            dict(row, source_household_id=index) for index, row in enumerate(rows)
        ]
        np.testing.assert_array_equal(_clock(rows), _clock(with_households))


class TestEntryClockUsBorn:
    @pytest.mark.parametrize("citizenship", [1, 2, 3])
    def test_us_born_clock_is_age_whatever_peinusyr_says(
        self, citizenship: int
    ) -> None:
        rows = [
            {"PRCITSHP": citizenship, "A_AGE": 7, "PEINUSYR": 0},
            {"PRCITSHP": citizenship, "A_AGE": 64, "PEINUSYR": 24},
            {"PRCITSHP": citizenship, "A_AGE": 85, "PEINUSYR": 99},
        ]
        np.testing.assert_array_equal(_clock(rows), [7.0, 64.0, 85.0])


class TestEntryClockStageOutput:
    def _mixed_population(self) -> pd.DataFrame:
        codes = [5, 19, 24, 26, 27, 28, 20, 27, 28]
        rows = (
            [{"PRCITSHP": 1, "A_AGE": 30 + index} for index in range(5)]
            + [{"PRCITSHP": 4, "PEINUSYR": 19, "A_AGE": 50, "source_year": 2023}]
            + [
                _noncitizen(
                    PEINUSYR=code,
                    A_LFSR=1 if index % 2 else 7,
                    WSAL_VAL=10_000.0 * (index % 2),
                    A_HSCOL=2 if index % 3 == 0 else 0,
                    CAID=1 if index % 4 == 0 else 2,
                    source_year=2023 + index % 3,
                    source_person_id=f"P{index}",
                )
                for index, code in enumerate(codes)
            ]
            + [_noncitizen(PENATVTY=327, CAID=1, PEINUSYR=27, source_year=2024)]
            + [
                _noncitizen(
                    PENATVTY=200, PEINUSYR=27, source_year=2024, source_person_id=key
                )
                for key in ("AF1", "AF2")
            ]
        )
        return _person_table(rows)

    def test_asec_labels_and_columns_are_otherwise_byte_identical(self) -> None:
        person = self._mixed_population()
        targets = dict(
            workers=2.0,
            students=1.0,
            anchor=10.0,
            humanitarian=_humanitarian_block(paroled_one_year={"afghanistan": 1.0}),
        )
        output = _run(person.copy(deep=True), **targets)

        # Running both label kernels directly reproduces the stage's output
        # before the clock, including the humanitarian marks.
        controls = _controls_from_parameters(
            _stage_spec(**targets).operations[1].parameters
        )
        codes, marks = _assign_ssn_card_codes(
            person,
            person["person_weight"].to_numpy(dtype=np.float64),
            seed=0,
            controls=controls,
            time_period=TIME_PERIOD,
        )
        expected = person.copy(deep=True)
        expected["ssn_card_type"] = pd.Series(codes, index=person.index).map(
            {
                0: "NONE",
                1: "CITIZEN",
                2: "NON_CITIZEN_VALID_EAD",
                3: "OTHER_NON_CITIZEN",
            }
        )
        expected["immigration_status_str"] = _derive_immigration_status(
            person, codes, marks, time_period=TIME_PERIOD
        )
        # The parole candidates are outside the labor force. An EAD on a
        # non-student worker must therefore come from the worker draw.
        workers = person["A_LFSR"].eq(1) & person["A_HSCOL"].ne(2)
        assert (marks == "PAROLED_ONE_YEAR").sum() == 1
        for result in (expected, output):
            worker_ssns = result.loc[workers, "ssn_card_type"]
            assert worker_ssns.eq("NON_CITIZEN_VALID_EAD").any()
            assert result["immigration_status_str"].eq("PAROLED_ONE_YEAR").sum() == 1
        pd.testing.assert_frame_equal(output.drop(columns=[YEARS]), expected)
        assert list(output.columns) == [*expected.columns, YEARS]
        assert output[YEARS].dtype == np.float64

    def test_stage_clock_is_the_clock_kernel_for_every_seed(self) -> None:
        person = self._mixed_population()
        for seed in (0, 11):
            output = _run(person.copy(deep=True), workers=2.0, students=1.0, seed=seed)
            np.testing.assert_array_equal(
                output[YEARS].to_numpy(),
                _asec_years_since_us_entry(person, seed=seed, time_period=TIME_PERIOD),
            )

    def test_stage_clock_is_complete_and_non_negative(self) -> None:
        output = _run(self._mixed_population(), workers=2.0, students=1.0)
        years = output[YEARS].to_numpy()
        assert np.isfinite(years).all()
        assert (years >= 0).all()
        us_born = output["PRCITSHP"].isin([1, 2, 3]).to_numpy()
        np.testing.assert_array_equal(
            years[us_born], output.loc[us_born, "A_AGE"].to_numpy(dtype=float)
        )


class TestEntryClockFrameIntegration:
    def test_with_us_immigration_inputs_writes_the_clock(self) -> None:
        rows = [{"PRCITSHP": 1, "A_AGE": 44}, _noncitizen(PEINUSYR=26)]
        result = with_us_immigration_inputs(
            _us_frame(rows), seed=0, time_period=TIME_PERIOD
        )
        person = result.table("person")
        assert list(person.columns[-3:]) == list(US_IMMIGRATION_OWNED_PERSON_COLUMNS)
        assert person.loc[0, YEARS] == 44.0
        assert person.loc[1, YEARS] in {5.0, 6.0}

    def test_a_labelled_base_without_the_clock_passes_through(self) -> None:
        rows = [
            {
                "PRCITSHP": 1,
                "ssn_card_type": "CITIZEN",
                "immigration_status_str": "CITIZEN",
            }
        ]
        frame = _us_frame(rows)
        result = with_us_immigration_inputs(frame, seed=0, time_period=TIME_PERIOD)
        assert result is frame
        assert YEARS not in result.table("person").columns

    def test_a_clock_without_labels_is_refused(self) -> None:
        frame = _us_frame([{"PRCITSHP": 1, YEARS: 30.0}])
        with pytest.raises(ValueError, match="partial"):
            with_us_immigration_inputs(frame, seed=0, time_period=TIME_PERIOD)


class TestTransferredEntryClockBound:
    """A transferred clock never runs longer than the recipient's life."""

    def test_caps_only_the_cells_the_transfer_filled(self) -> None:
        person = pd.DataFrame(
            {
                "age": [3.0, 3.0, 40.0, 7.6, 3.0],
                YEARS: [8.0, 2.0, 45.0, 9.0, 66.0],
            }
        )
        # The last row is a source row (an ASEC age that contradicts its
        # band); the stage's band-last rule stands there.
        mutable = np.asarray([True, True, True, True, False])

        bounded, counts = bound_transferred_us_entry_clock(person, mutable_rows=mutable)

        assert bounded.tolist() == [4.0, 2.0, 41.0, 8.0, 66.0]
        assert counts == {
            "cells_checked": 4,
            "cells_capped_at_age_plus_one": 3,
        }
        assert person[YEARS].tolist() == [8.0, 2.0, 45.0, 9.0, 66.0]

    @pytest.mark.parametrize(
        ("age", "clock"),
        [(np.nan, 6.0), (3.0, np.nan), (np.inf, 6.0), (3.0, np.inf)],
        ids=["nan-age", "nan-clock", "inf-age", "inf-clock"],
    )
    def test_refuses_a_filled_cell_it_cannot_bound(
        self, age: float, clock: float
    ) -> None:
        person = pd.DataFrame({"age": [3.0, age], YEARS: [2.0, clock]})
        with pytest.raises(ValueError, match="1 transferred years_since_us_entry"):
            bound_transferred_us_entry_clock(
                person, mutable_rows=np.asarray([True, True])
            )
        # A source row the bound cannot judge keeps its values.
        bounded, counts = bound_transferred_us_entry_clock(
            person, mutable_rows=np.asarray([True, False])
        )
        np.testing.assert_array_equal(bounded, [2.0, clock])
        assert counts == {"cells_checked": 1, "cells_capped_at_age_plus_one": 0}

    @pytest.mark.parametrize("column", ["age", YEARS])
    def test_refuses_a_table_without_age_or_clock(self, column: str) -> None:
        person = pd.DataFrame({"age": [3.0], YEARS: [2.0]})
        with pytest.raises(ValueError, match=rf"\['{column}'\]"):
            bound_transferred_us_entry_clock(
                person.drop(columns=[column]), mutable_rows=np.asarray([True])
            )


def _clocked_composition_frame(lpr_years: list[float]) -> Frame:
    frame = _composition_frame(citizens=930, other=len(lpr_years), ead=10, none=30)
    person = frame.table("person")
    years = np.full(len(person), 40.0)
    other = (person["ssn_card_type"] == "OTHER_NON_CITIZEN").to_numpy()
    years[other] = lpr_years
    person[YEARS] = years
    return frame.replace_tables(person=person)


def _set_first_nan(years: np.ndarray) -> None:
    years[0] = np.nan


def _set_first_positive_infinity(years: np.ndarray) -> None:
    years[0] = np.inf


def _set_first_negative_infinity(years: np.ndarray) -> None:
    years[0] = -np.inf


def _set_first_negative(years: np.ndarray) -> None:
    years[0] = -1.0


def _set_all_default(years: np.ndarray) -> None:
    years[:] = 5.0


class TestEntryClockSummaryAndGate:
    def test_summary_reports_the_lpr_share_under_five_years(self) -> None:
        frame = _clocked_composition_frame([0.0, 3.0, 4.0, 5.0] + [12.0] * 26)
        summary = us_immigration_composition_summary(frame)[YEARS]
        lpr = summary["by_status"]["LEGAL_PERMANENT_RESIDENT"]
        # 30 OTHER_NON_CITIZEN rows (clock as given) and 10 EAD holders
        # (clock 40) carry the LPR label.
        assert lpr["population"] == 40.0
        assert lpr["under_5_years_population"] == 3.0
        assert lpr["under_5_years_share"] == pytest.approx(3.0 / 40.0)
        assert lpr["bands"] == {"0-4": 3.0, "5-9": 1.0, "10-19": 26.0, "20+": 10.0}
        assert summary["non_citizen"]["population"] == 70.0
        assert summary["bar_years"] == 5.0

    def test_summary_is_none_without_the_clock(self) -> None:
        summary = us_immigration_composition_summary(_composition_frame())
        assert summary[YEARS] is None

    def test_gate_passes_with_a_derived_clock(self) -> None:
        gate = us_immigration_composition_gate(
            _clocked_composition_frame([2.0] * 10 + [15.0] * 20),
            time_period=TIME_PERIOD,
            controls=_plausible_controls(),
        )
        assert gate.passed, gate.failures
        assert gate.details["summary"][YEARS]["non_citizen"]["population"] == 70.0

    def test_gate_tolerates_a_pre_776_frame_without_the_clock(self) -> None:
        gate = us_immigration_composition_gate(
            _composition_frame(),
            time_period=TIME_PERIOD,
            controls=_plausible_controls(),
        )
        assert gate.passed, gate.failures

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            (_set_first_nan, "no finite value"),
            (_set_first_positive_infinity, "no finite value"),
            (_set_first_negative_infinity, "no finite value"),
            (_set_first_negative, "negative"),
            (_set_all_default, "engine default"),
        ],
        ids=["nan", "positive-infinity", "negative-infinity", "negative", "default"],
    )
    def test_gate_fails_on_a_non_finite_negative_or_default_clock(
        self, change, match: str
    ) -> None:
        frame = _clocked_composition_frame([2.0] * 10 + [15.0] * 20)
        person = frame.table("person")
        years = person[YEARS].to_numpy(dtype=np.float64, copy=True)
        change(years)
        person[YEARS] = years
        frame = frame.replace_tables(person=person)
        gate = us_immigration_composition_gate(
            frame, time_period=TIME_PERIOD, controls=_plausible_controls()
        )
        assert not gate.passed
        assert any(match in failure for failure in gate.failures)

    def test_gate_reads_the_default_signature_on_non_citizens_alone(self) -> None:
        # Citizens keep a measured clock (40); every non-citizen carries the
        # engine default, so the clock reads as default-filled.
        frame = _clocked_composition_frame([5.0] * 30)
        person = frame.table("person")
        non_citizen = (person["ssn_card_type"] != "CITIZEN").to_numpy()
        years = person[YEARS].to_numpy(dtype=np.float64, copy=True)
        years[non_citizen] = 5.0
        person[YEARS] = years
        frame = frame.replace_tables(person=person)
        assert (years[~non_citizen] == 40.0).all()

        gate = us_immigration_composition_gate(
            frame, time_period=TIME_PERIOD, controls=_plausible_controls()
        )

        assert not gate.passed
        assert len(gate.failures) == 1
        assert "every non-citizen carries the engine default" in gate.failures[0]

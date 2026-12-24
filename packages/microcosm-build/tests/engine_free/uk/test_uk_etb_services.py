from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.etb_services import (
    UK_ETB_SERVICES_FIT_NAME,
    UKETBServicesResult,
    UKETBServicesStageTransform,
    build_nhs_cell_table,
    clean_etb_services_table,
    donor_realized_ranges,
    household_grain_services_predictors,
    impute_etb_services,
    load_etb_services_anchors,
    parse_nhs_age_bounds,
    rail_fare_index_denominator_key,
    support_clip_to_donor,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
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


def _raw_etb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "year": [2023, 2024, 2024],
            "adults": [9, 2, 1],
            "childs": [9, 1, 0],
            "disinc": [9, 100.0, 200.0],
            "educ": [9, 10.0, 20.0],
            "rail": [9, 2.0, 4.0],
            "bussub": [9, 1.0, 3.0],
            "hhold_adj_weight": [9, 5.0, 6.0],
            "noretd": [9, 0, 1],
            "primed": [9, 1, 0],
            "secoed": [9, 2, 0],
            "furted": [9, 0, 1],
            "disliv": [9, 7.0, 8.0],
            "pips": [9, 3.0, 4.0],
        }
    )


def test_etb_services_feature_maps_and_annualized_outputs() -> None:
    donor = clean_etb_services_table(_raw_etb())

    assert donor["is_adult"].tolist() == [2, 1]
    assert donor["hbai_household_net_income"].tolist() == [5200.0, 10400.0]
    assert donor["count_primary_education"].tolist() == [1, 0]
    assert donor["dla"].tolist() == [7.0, 8.0]
    assert donor["pip"].tolist() == [3.0, 4.0]
    assert donor["weight"].tolist() == [5.0, 6.0]
    assert donor["dfe_education_spending"].tolist() == [520.0, 1040.0]
    assert donor["rail_subsidy_spending"].tolist() == [104.0, 208.0]
    assert donor["bus_subsidy_spending"].tolist() == [52.0, 156.0]


def test_household_grain_predictors_match_per_capita_round_trip_identity() -> None:
    person_level = pd.DataFrame(
        {
            "household_id": [1, 1, 2],
            "is_adult": [1, 1, 1],
            "is_child": [0, 1, 0],
            "is_SP_age": [0, 0, 1],
            "count_primary_education": [0, 1, 0],
            "count_secondary_education": [1, 0, 0],
            "count_further_education": [0, 0, 1],
            "dla": [2.0, 3.0, 4.0],
            "pip": [0.5, 0.5, 1.0],
            "hbai_household_net_income": [50.0, 50.0, 200.0],
        }
    )

    direct = household_grain_services_predictors(person_level)

    per_capita = direct.copy()
    counts = person_level.groupby("household_id").size()
    for column in ["dfe_education_spending", "rail_subsidy_spending"]:
        per_capita[column] = [100.0, 300.0]
        person_level[column] = person_level["household_id"].map(
            per_capita[column] / counts
        )

    assert direct.loc[1, "is_adult"] == 2
    assert person_level.groupby("household_id")[
        ["dfe_education_spending", "rail_subsidy_spending"]
    ].sum().loc[1].tolist() == [100.0, 100.0]


def test_etb_services_chain_order_and_records(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeModel:
        def __init__(self, *, n_estimators, seed, gate_calibration):
            assert n_estimators == 100
            assert seed == 0
            assert gate_calibration == "in_sample"
            self.calls = []

        def start_chain(self, donor, predictors, targets, *, weights):
            assert weights == "weight"
            assert targets == [
                "dfe_education_spending",
                "rail_subsidy_spending",
                "bus_subsidy_spending",
            ]
            return {"targets": targets}

        def fit_draw_next(
            self,
            donor,
            recipient_base,
            raw,
            *,
            state,
            weights,
            quantiles,
            sign_uniforms,
        ):
            # Each step draws from uniforms keyed on the recipients' own ids.
            for uniforms in (quantiles, sign_uniforms):
                assert uniforms.shape == (len(recipient_base),)
            return type(
                "Result",
                (),
                {
                    "raw_draw": pd.Series(
                        [float(len(raw.columns) + 1)], index=raw.index
                    ),
                    "weight_kind": "explicit",
                    "state": state,
                },
            )()

    import microcosm.fit as fit_module

    monkeypatch.setattr(fit_module, "RegimeGatedQRF", _FakeModel)

    donor = clean_etb_services_table(_raw_etb())
    recipient = donor.iloc[:1].drop(
        columns=[
            "weight",
            "dfe_education_spending",
            "rail_subsidy_spending",
            "bus_subsidy_spending",
        ]
    )

    draws, records = impute_etb_services(
        donor, recipient, seed=0, record_ids=np.arange(1, len(recipient) + 1)
    )

    assert draws.columns.tolist() == [
        "dfe_education_spending",
        "rail_subsidy_spending",
        "bus_subsidy_spending",
    ]
    assert draws.iloc[0].tolist() == [1.0, 2.0, 3.0]
    assert [record.fit_name for record in records] == [
        f"{UK_ETB_SERVICES_FIT_NAME}:dfe_education_spending",
        f"{UK_ETB_SERVICES_FIT_NAME}:rail_subsidy_spending",
        f"{UK_ETB_SERVICES_FIT_NAME}:bus_subsidy_spending",
    ]


def test_services_support_clip_ranges_and_rail_ratio() -> None:
    donor = clean_etb_services_table(_raw_etb())
    draws = pd.DataFrame(
        {
            "dfe_education_spending": [-1.0, 9999.0],
            "rail_subsidy_spending": [-1.0, 9999.0],
            "bus_subsidy_spending": [-1.0, 9999.0],
        }
    )

    clip_result = support_clip_to_donor(draws, donor)
    clipped = clip_result.clipped

    assert clipped["dfe_education_spending"].tolist() == [520.0, 1040.0]
    assert donor_realized_ranges(donor)["rail_subsidy_spending"] == (104.0, 208.0)
    assert clip_result.receipt.evidence()["columns"]["rail_subsidy_spending"] == {
        "donor_min": 104.0,
        "donor_max": 208.0,
        "clipped_low_rows": 1,
        "clipped_high_rows": 1,
        "rows_considered": 2,
    }
    transform = UKETBServicesStageTransform(stage=object(), engine=object())
    transform.last_result = UKETBServicesResult(
        frame=object(),
        support_clip=clip_result.receipt,
    )
    assert transform.checkpoint_metadata()["evidence"] == {
        "stage": "etb_services",
        "support_clip": clip_result.receipt.evidence(),
        "nhs_cells": {},
    }
    fare_index = load_etb_services_anchors()[rail_fare_index_denominator_key()]["value"]
    assert 116.5 / fare_index == pytest.approx(100.0)


def _nhs_raw() -> pd.DataFrame:
    rows = []
    for age_group, activity, cost in [
        ("0 years", 10.0, 100.0),
        ("85-89", 20.0, 300.0),
        ("90-94", 30.0, 600.0),
        ("95 years or older", 40.0, 1000.0),
    ]:
        for metric, total in [
            ("Activity Count", activity),
            ("Total Cost", cost),
        ]:
            rows.append(
                {
                    "Age group": age_group,
                    "Gender": "Female",
                    "Service": "A&E",
                    "Metric": metric,
                    "Total": total,
                }
            )
    return pd.DataFrame(rows)


def test_nhs_age_parsing_preserves_native_top_bands() -> None:
    assert parse_nhs_age_bounds("0 years") == (0, 1)
    assert parse_nhs_age_bounds("95 years or older") == (95, 120)
    assert parse_nhs_age_bounds("85-89") == (85, 90)

    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "person_household_id": [1, 1, 2, 3],
            "age": [0, 85, 90, 95],
            "gender": ["FEMALE", "FEMALE", "FEMALE", "FEMALE"],
        }
    )
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 3],
            "household_weight": [2.0, 3.0, 4.0],
        }
    )

    cells = build_nhs_cell_table(_nhs_raw(), person, household)
    top = cells[cells["Lower age"] >= 85].sort_values("Lower age")

    assert list(zip(top["Lower age"], top["Upper age"], strict=True)) == [
        (85, 90),
        (90, 95),
        (95, 120),
    ]
    assert top["Activity Count"].tolist() == [20.0, 30.0, 40.0]
    assert top["Total Cost"].tolist() == [300.0, 600.0, 1000.0]
    assert top["Total people"].tolist() == [2.0, 3.0, 4.0]
    assert np.isclose(
        cells["Per-person average spending"].mul(cells["Total people"]).sum(),
        load_etb_services_anchors()["nhs_budget_2025_26"]["value"],
    )


def test_recipient_predictors_derive_education_counts_and_aggregate() -> None:
    # Regression for the licensed-build crash: count_*_education are not
    # engine variables — they derive from person current_education and
    # aggregate to household, like the person-entity benefit predictors.
    from types import SimpleNamespace

    import numpy as np

    from microcosm.build.uk_runtime.etb_services import recipient_predictors
    from microcosm.build.uk_runtime.national_frame import uk_national_frame

    entities = {
        "is_adult": "person",
        "is_child": "person",
        "is_SP_age": "person",
        "dla": "person",
        "pip": "person",
        "hbai_household_net_income_before_reset_to_zero": "household",
        "current_education": "person",
    }
    values = {
        "is_adult": np.array([1.0, 1.0, 0.0, 1.0]),
        "is_child": np.array([0.0, 0.0, 1.0, 0.0]),
        "is_SP_age": np.array([0.0, 1.0, 0.0, 0.0]),
        "dla": np.array([0.0, 100.0, 0.0, 0.0]),
        "pip": np.array([50.0, 0.0, 0.0, 0.0]),
        "hbai_household_net_income_before_reset_to_zero": np.array([1e4, 2e4]),
        "current_education": np.array(
            ["NOT_IN_EDUCATION", "TERTIARY", "PRIMARY", "LOWER_SECONDARY"]
        ),
    }

    class _FakeEngine:
        country = "uk"

        def variable_metadata(self, name):
            return SimpleNamespace(entity=entities[name])

        def materialize(self, frame, variables, period):
            return {variable: values[variable] for variable in variables}

    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "person_household_id": [10, 10, 10, 20],
            "person_benunit_id": [100, 100, 100, 200],
            "is_uc_claimant": [True, True, False, True],
        }
    )
    benunit = pd.DataFrame({"benunit_id": [100, 200], "benunit_household_id": [10, 20]})
    household = pd.DataFrame({"household_id": [10, 20], "household_weight": [1.0, 1.0]})
    frame = uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period="2023",
    )

    result = recipient_predictors(frame, _FakeEngine())

    # The adult and child counts are the FRS family roles (microcosm#1095).
    assert result["is_adult"].tolist() == [2.0, 1.0]
    assert result["is_child"].tolist() == [1.0, 0.0]
    assert result["count_primary_education"].tolist() == [1.0, 0.0]
    assert result["count_secondary_education"].tolist() == [0.0, 1.0]
    assert result["count_further_education"].tolist() == [1.0, 0.0]
    assert result["is_SP_age"].tolist() == [1.0, 0.0]
    assert result["dla"].tolist() == [100.0, 0.0]
    assert result["hbai_household_net_income"].tolist() == [1e4, 2e4]


def _receipt_frame():
    import numpy as np

    from microcosm.build.uk_runtime.national_frame import uk_national_frame
    from microcosm.frame import WeightKind

    return uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2, 3],
                "person_benunit_id": [1, 2, 2],
                "person_household_id": [1, 2, 2],
                "age": [40, 35, 6],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame({"household_id": [1, 2]}),
        time_period="2024",
        weight_kind=WeightKind.IMPORTANCE,
        household_weights=np.array([10.0, 30.0]),
    )


def _receipt_stage(name: str, fit_kind: str):
    from microcosm.build.source_manifest import SourceStageSpec

    return SourceStageSpec.from_mapping(
        {
            "stage": name,
            "survey": "test",
            "source": "test",
            "grain": "household",
            "artifacts": [],
            "operations": [{"kind": fit_kind, "seed": 0}],
            "outputs": [],
        }
    )


def test_the_support_clip_receipt_gives_the_frames_clone_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every geographic clone's draws are clipped, so the clip receipt gives
    the frame's clone count from two clones up, for the support-clip check to
    multiply its row allowances by; a one-clone receipt keeps its form
    (microcosm#931)."""

    import numpy as np

    from microcosm.build.uk_runtime import etb_services as module
    from test_support.microcosm_build.uk_clone_first_frames import clone_first_frame

    household_columns = list(module.UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS)
    clipped = household_columns[:3]
    donor = pd.DataFrame({column: [1.0, 2.0] for column in clipped})
    monkeypatch.setattr(module, "assert_rules_engine_country", lambda *_: None)
    monkeypatch.setattr(
        module,
        "etb_services_configuration",
        lambda _stage: {
            "year": 2024,
            "weeks_in_year": 52,
            "rail_fare_index": 1.0,
            "nhs_budget": 1.0,
        },
    )
    monkeypatch.setattr(module, "etb_donor_aging_plan", lambda _stage: None)
    monkeypatch.setattr(module, "clean_etb_services_table", lambda raw, **_: raw)
    monkeypatch.setattr(module, "recipient_predictors", lambda *_: pd.DataFrame())
    monkeypatch.setattr(module, "_qrf_seed", lambda _stage: 0)

    def impute(*_args, record_ids, **_kwargs):
        # Every household draws above the donor's range.
        columns = [*household_columns, "rail_subsidy_spending"]
        return (
            pd.DataFrame({column: np.full(len(record_ids), 3.0) for column in columns}),
            (module.FitWeightRecord("etb_services:test", "explicit"),),
        )

    monkeypatch.setattr(module, "impute_etb_services", impute)
    monkeypatch.setattr(module, "support_clip_exempt", lambda _stage: ())
    monkeypatch.setattr(module, "etb_bus_support_pricing", lambda _s, d, **_: (d, {}))
    monkeypatch.setattr(
        module,
        "allocate_nhs_by_age_gender",
        lambda person, **_: (
            pd.DataFrame(
                {
                    column: np.zeros(len(person))
                    for column in module.UK_NHS_OUTPUT_COLUMNS
                }
            ),
            {},
        ),
    )

    def clip(frame) -> dict:
        transform = module.UKETBServicesStageTransform(
            stage=_receipt_stage("etb_services", "fit_weighted_qrf_chain"),
            engine=object(),
            donor=donor,
        )
        transform(frame)
        return transform.checkpoint_metadata()["evidence"]["support_clip"]

    one = clip(_receipt_frame())
    assert set(one) == {"columns"}
    assert {receipt["clipped_high_rows"] for receipt in one["columns"].values()} == {2}
    cloned = clip(clone_first_frame(_receipt_frame(), 3))
    assert cloned["clone_count"] == 3
    assert set(cloned["columns"]) == set(clipped)
    assert {receipt["clipped_high_rows"] for receipt in cloned["columns"].values()} == {
        6
    }


def test_stage_transform_records_its_mass_conservation_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from microcosm.build.uk_runtime import etb_services as module

    frame = _receipt_frame()
    household_columns = list(module.UK_ETB_SERVICES_HOUSEHOLD_OUTPUT_COLUMNS)
    draws = pd.DataFrame(
        {column: [1.0, 2.0] for column in [*household_columns, "rail_subsidy_spending"]}
    )
    nhs = pd.DataFrame(
        {column: [1.0, 2.0, 3.0] for column in module.UK_NHS_OUTPUT_COLUMNS}
    )
    monkeypatch.setattr(module, "assert_rules_engine_country", lambda *_: None)
    monkeypatch.setattr(
        module,
        "etb_services_configuration",
        lambda _stage: {
            "year": 2024,
            "weeks_in_year": 52,
            "rail_fare_index": 1.0,
            "nhs_budget": 1.0,
        },
    )
    monkeypatch.setattr(module, "etb_donor_aging_plan", lambda _stage: None)
    monkeypatch.setattr(module, "clean_etb_services_table", lambda raw, **_: raw)
    monkeypatch.setattr(module, "recipient_predictors", lambda *_: pd.DataFrame())
    monkeypatch.setattr(module, "_qrf_seed", lambda _stage: 0)
    monkeypatch.setattr(
        module,
        "impute_etb_services",
        lambda *_, **__: (
            draws,
            (module.FitWeightRecord("etb_services:test", "explicit"),),
        ),
    )
    monkeypatch.setattr(module, "support_clip_exempt", lambda _stage: ())
    monkeypatch.setattr(
        module,
        "support_clip_to_donor",
        lambda d, *_a, **_k: SimpleNamespace(
            clipped=d, receipt=SimpleNamespace(evidence=lambda: {})
        ),
    )
    monkeypatch.setattr(module, "etb_bus_support_pricing", lambda _s, d, **_: (d, {}))
    monkeypatch.setattr(
        module, "allocate_nhs_by_age_gender", lambda *_, **__: (nhs, {})
    )
    transform = module.UKETBServicesStageTransform(
        stage=_receipt_stage("etb_services", "fit_weighted_qrf_chain"),
        engine=object(),
        donor=pd.DataFrame({"weight": [1.0]}),
    )

    result = transform(frame)

    assert result.weights_for("household").values.tolist() == [10.0, 30.0]
    receipt = result.mass_log[-1]
    assert receipt.reason == module.UK_ETB_SERVICES_MASS_CONSERVATION_REASON
    assert receipt.old_total == receipt.new_total == 40.0
    assert receipt.declared_factor == 1.0


def test_etb_draws_move_only_for_the_households_whose_inputs_move() -> None:
    """Keyed on household ids: reordering, one changed and one added move no other."""

    from test_support.microcosm_build.uk_keyed_draws import (
        assert_draws_are_keyed_on_ids,
    )

    donor = clean_etb_services_table(_raw_etb())
    recipient = donor.iloc[:8].drop(
        columns=[
            "weight",
            "dfe_education_spending",
            "rail_subsidy_spending",
            "bus_subsidy_spending",
        ]
    )

    def draw(rows: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
        draws, _ = impute_etb_services(
            donor, rows, seed=0, record_ids=ids, n_estimators=5
        )
        return draws.reset_index(drop=True)

    assert_draws_are_keyed_on_ids(
        draw,
        recipient,
        np.arange(1, len(recipient) + 1),
        perturbed_column="hbai_household_net_income",
        perturbed_value=54_321.0,
    )


# --- the stage shares the columns it leaves unchanged ------------------------

#: The engine variables the stand-in engine below answers per household; it
#: answers every other one per person.
_SHARING_HOUSEHOLD_VARIABLES = frozenset(
    {"hbai_household_net_income_before_reset_to_zero"}
)
_SHARING_REGIONS = np.array(
    ["LONDON", "SOUTH_EAST", "NORTH_WEST", "SCOTLAND", "WALES", "NORTHERN_IRELAND"]
)
_SHARING_EDUCATION = np.array(
    ["NOT_IN_EDUCATION", "PRIMARY", "LOWER_SECONDARY", "UPPER_SECONDARY", "TERTIARY"]
)


class _SharingEngine:
    """Answers the stage's predictors from the frame's own columns."""

    country = "uk"

    def variable_metadata(self, name):
        entity = "household" if name in _SHARING_HOUSEHOLD_VARIABLES else "person"
        return SimpleNamespace(entity=entity)

    def materialize(self, frame, variables, period):
        person = frame.table("person")
        household = frame.table("household")
        person_ids = person["person_id"].to_numpy()
        answers = {
            "is_SP_age": person["age"].to_numpy() >= 66,
            "dla": np.where(person_ids % 7 == 0, 1_500.0, 0.0),
            "pip": np.where(person_ids % 5 == 0, 2_500.0, 0.0),
            "hbai_household_net_income_before_reset_to_zero": (
                8_000.0 + 1_500.0 * (household["household_id"].to_numpy() % 17)
            ),
            "current_education": _SHARING_EDUCATION[person_ids % 5],
        }
        return {name: answers[name] for name in variables}


def _sharing_stage():
    """The committed stage without its donor aging, which needs policyengine-uk."""

    committed = load_country_spec("uk").sources.stage_map()["etb_services"]
    return dataclasses.replace(
        committed,
        operations=tuple(
            operation
            for operation in committed.operations
            if operation.kind != "age_donor_columns"
        ),
    )


def _sharing_donor() -> pd.DataFrame:
    """Sixty ETB households of 2024, and one of 2023 the cleaning leaves out."""

    rows = np.arange(61)
    return pd.DataFrame(
        {
            "year": np.where(rows == 60, 2023, 2024),
            "adults": 1 + rows % 3,
            "childs": rows % 4 % 3,
            "disinc": 150.0 + 25.0 * (rows % 20),
            "educ": np.where(rows % 4 % 3 > 0, 40.0 + 5.0 * (rows % 7), 0.0),
            "rail": 1.0 + (rows % 6),
            "bussub": 0.5 + (rows % 5) / 2.0,
            "hhold_adj_weight": 1.0 + (rows % 4) / 4.0,
            "noretd": (rows % 5 == 0).astype(int),
            "primed": (rows % 4 == 1).astype(int),
            "secoed": (rows % 4 == 2).astype(int),
            "furted": (rows % 6 == 3).astype(int),
            "disliv": np.where(rows % 7 == 0, 30.0, 0.0),
            "pips": np.where(rows % 5 == 0, 50.0, 0.0),
        }
    )


def _sharing_frame():
    """Forty-two households of two people each, the first of them a claimant.

    The people carry the nts_bus_travel stage's journeys and concessionary
    eligibility, which the bus support pricing reads.
    """

    households = 42
    household_ids = np.arange(1, households + 1)
    members = np.arange(2 * households)
    regions = _SHARING_REGIONS[household_ids % len(_SHARING_REGIONS)]
    ages = np.where(members % 2 == 0, 25 + members % 60, members % 17)
    in_london = np.repeat(regions, 2) == "LONDON"
    person = pd.DataFrame(
        {
            "person_id": members + 1,
            "person_benunit_id": np.repeat(household_ids, 2),
            "person_household_id": np.repeat(household_ids, 2),
            "age": ages,
            "gender": np.where(members % 2 == 0, "MALE", "FEMALE"),
            "is_uc_claimant": (members % 2 == 0) | (members % 6 == 1),
            "employment_income": 1_000.0 * (members % 23),
            "bus_in_london_trips": np.where(in_london, 4.0 * (members % 30), 0.0),
            "other_local_bus_trips": np.where(in_london, 0.0, 3.0 * (members % 25)),
            "bus_pass_eligible": ages >= 66,
        }
    )
    benunit = pd.DataFrame(
        {"benunit_id": household_ids, "is_married": household_ids % 3 == 0}
    )
    household = pd.DataFrame(
        {
            "household_id": household_ids,
            "region": regions,
            "council_tax": 900.0 + 50.0 * (household_ids % 9),
        }
    )
    return with_receipts(
        with_platform_independent_floats(
            uk_national_frame(
                person=person,
                benunit=benunit,
                household=household,
                household_weights=100.0 + 10.0 * (household_ids % 7),
                time_period="2024",
            )
        )
    )


def _impute_services(frame):
    return UKETBServicesStageTransform(
        stage=_sharing_stage(), engine=_SharingEngine(), donor=_sharing_donor()
    )(frame)


#: The stage, which fits a model, so its digest is recorded per machine. It
#: adds the services' spending to the household table and the NHS use to the
#: person table.
_SHARING_STEPS = {
    "etb_services.UKETBServicesStageTransform.__call__": SharingStep(
        run=_impute_services,
        source=_sharing_frame,
        digest=on_this_machine(
            "e3a5b4bdb421f1675ff87be5ed12148ece3947067e99056e75347d1f9637d43b"
        ),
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

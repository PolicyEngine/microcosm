"""Synthetic contracts for the ACS donor and independent CPS bedroom draw."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.acs_bedrooms as module
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_bedrooms import (
    prepare_acs_bedroom_donor,
    with_cps_bedrooms,
    within_state_rent_ranks,
)
from microcosm.fit.categorical import (
    BoostedClassifierSettings,
    CategoricalClassifier,
    inverse_cdf_draw,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights


def _frame(household: pd.DataFrame, *, acs: bool) -> Frame:
    ids = household["household_id"].to_numpy()
    members = np.repeat(ids, 2)
    head = np.tile([True, False], len(ids))
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(members) + 1, dtype=np.int64),
            "person_household_id": members,
            "person_tax_unit_id": members,
            "person_spm_unit_id": members,
            "person_family_id": members,
            "person_marital_unit_id": members,
            "age": np.where(head, np.repeat(np.arange(len(ids)) * 5 + 30, 2), 12),
            "is_household_head": head,
            "pre_subsidy_rent": np.repeat(
                np.array([100, 200, 200, np.nan, 1_000, 0, 0, 0]) * 12,
                2,
            ),
        }
    )
    person.loc[~head, "pre_subsidy_rent"] = 0.0
    tables = {"person": person, "household": household}
    for entity in ("tax_unit", "spm_unit", "family", "marital_unit"):
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.array([1, 2, 1, 4, 5, 6, 7, 8], dtype=float),
                WeightKind.DESIGN,
            )
        },
        pd.Series("acs_2024_1yr" if acs else "cps", index=person.index, name="stratum"),
        metadata={"synthetic_bedroom_fixture": True},
    )


def _acs() -> Frame:
    return _frame(
        pd.DataFrame(
            {
                "household_id": np.arange(1, 9, dtype=np.int64),
                "SERIALNO": [f"synthetic-{i}" for i in range(8)],
                "state_fips": [6, 6, 6, 6, 36, 6, 6, 6],
                "TYPEHUGQ": [1] * 8,
                "NP": [2] * 8,
                "TEN": [3, 3, 3, 3, 3, 1, 2, 4],
                "BDSP": [0, 2, 99, 1, 3, 5, 6, 4],
                "FBDSP": [0] * 8,
                "WGTP": [1, 2, 1, 4, 5, 6, 7, 8],
                "RNTP": [100, 200, 200, np.nan, 1_000, np.nan, np.nan, np.nan],
                "ADJHSG": [1_000_000] * 8,
                "acs_monthly_contract_rent": [
                    100,
                    200,
                    200,
                    np.nan,
                    1_000,
                    np.nan,
                    np.nan,
                    np.nan,
                ],
                "bedrooms": [0, 2, 99, 1, 3, 5, 6, 4],
            }
        ),
        acs=True,
    )


def _cps() -> Frame:
    return _frame(
        pd.DataFrame(
            {
                "household_id": np.arange(1, 9, dtype=np.int64),
                "household_source_id": np.arange(101, 109, dtype=np.int64),
                "state_fips": [6, 6, 6, 6, 36, 6, 6, 6],
                "tenure_type": ["RENTED"] * 5
                + ["OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT", "NONE"],
            }
        ),
        acs=False,
    )


def _replace(frame: Frame, entity: str, table: pd.DataFrame) -> Frame:
    tables = {name: frame.table(name).copy() for name in frame.entities}
    tables[entity] = table
    return Frame(
        tables,
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


class _ProbabilityFit:
    def __init__(self, training: pd.DataFrame, calls: list) -> None:
        self.classes_ = np.sort(training["bedrooms"].unique())
        self.calls = calls

    def predict_from_uniforms(self, features, uniforms):
        # Probabilities vary with the recipient: verify conditional inverse-CDF
        # draws, not an argmax or an unconditional draw from donor frequencies.
        probabilities = np.ones((len(features), len(self.classes_)), dtype=float)
        probabilities[:, 0] = features["head_age"].to_numpy() / 10 + 1
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        self.calls.append(
            (
                features.copy(),
                uniforms.copy(),
                probabilities.copy(),
                self.classes_.copy(),
            )
        )
        return pd.DataFrame(
            {"bedrooms": self.classes_[inverse_cdf_draw(probabilities, uniforms)]},
            index=features.index,
        )

    def predict(self, *args, **kwargs):
        raise AssertionError("Bedrooms must use the identity-keyed uniform stream.")


@pytest.fixture
def spy_classifier(monkeypatch):
    fitted = []
    drawn = []

    class SpyClassifier:
        def __init__(self, **kwargs):
            self.settings = kwargs

        def fit(self, training, predictors, targets, *, weights):
            assert targets == ["bedrooms"]
            assert weights == "household_weight"
            fitted.append((training.copy(), tuple(predictors), self.settings))
            return _ProbabilityFit(training, drawn)

    monkeypatch.setattr(module, "CategoricalClassifier", SpyClassifier)
    return fitted, drawn


def test_within_state_ranks_share_tie_midpoints_and_exclude_missing_rent():
    rent = np.array([100, 200, 200, np.nan, 1_000, 2_000, 0], dtype=float)
    states = np.array([6, 6, 6, 6, 36, 36, 48])
    weights = np.array([1, 2, 1, 1_000, 1, 3, 2], dtype=float)
    expected = np.array([0.125, 0.625, 0.625, np.nan, 0.125, 0.625, 0.5])

    np.testing.assert_allclose(within_state_rent_ranks(rent, states, weights), expected)
    # Annualising one state's rent, changing another state's level, and
    # rescaling survey weights leave each population's ranks comparable.
    scaled = rent * np.where(states == 6, 12, 40)
    np.testing.assert_allclose(
        within_state_rent_ranks(scaled, states, weights * 7), expected
    )
    order = np.array([6, 2, 4, 1, 5, 3, 0])
    np.testing.assert_allclose(
        within_state_rent_ranks(rent[order], states[order], weights[order]),
        expected[order],
    )


@pytest.mark.parametrize("bad_rent", [-1.0, np.inf, -np.inf])
def test_rank_rejects_invalid_amounts(bad_rent):
    with pytest.raises(ValueError):
        within_state_rent_ranks(np.array([bad_rent]), np.array([6]), np.array([1.0]))


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("FBDSP", 1),
        ("FBDSP", np.nan),
        ("TYPEHUGQ", 2),
        ("TYPEHUGQ", 3),
        ("NP", 0),
        ("WGTP", 0),
        ("WGTP", -1),
        ("BDSP", np.nan),
    ],
)
def test_training_exclusions_precede_rank_and_preserve_native_counts(column, value):
    frame = _acs()
    household = frame.table("household").copy()
    household.loc[2, column] = value
    before = _replace(frame, "household", household)
    snapshots = {
        entity: before.table(entity).copy(deep=True) for entity in before.entities
    }
    donor = prepare_acs_bedroom_donor(before)

    assert "synthetic-2" not in donor["SERIALNO"].tolist()
    kept = donor.set_index("SERIALNO")
    assert kept.loc["synthetic-0", "rent_rank"] == pytest.approx(1 / 6)
    assert kept.loc["synthetic-1", "rent_rank"] == pytest.approx(2 / 3)
    for entity in before.entities:
        pd.testing.assert_frame_equal(before.table(entity), snapshots[entity])


def test_donor_uses_2024_raw_household_weights_and_retains_top_codes():
    frame = _acs()
    household = frame.table("household").copy()
    household["WGTP"] = [4, 1, 3, 20, 6, 2, 4, 8]
    donor = prepare_acs_bedroom_donor(_replace(frame, "household", household))
    ordered = donor.set_index("SERIALNO")

    np.testing.assert_array_equal(ordered["household_weight"], household["WGTP"])
    assert ordered.loc["synthetic-0", "bedrooms"] == 0
    assert ordered.loc["synthetic-2", "bedrooms"] == 99
    assert ordered.loc["synthetic-0", "rent_rank"] == pytest.approx(0.25)
    assert ordered.loc["synthetic-1", "rent_rank"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="2024"):
        prepare_acs_bedroom_donor(frame, vintage=2022)


def test_donor_requires_allocation_evidence_and_honors_caller_cohort():
    frame = _acs()
    with pytest.raises(ValueError, match="FBDSP"):
        prepare_acs_bedroom_donor(
            _replace(frame, "household", frame.table("household").drop(columns="FBDSP"))
        )
    mask = np.ones(frame.n("household"), dtype=bool)
    mask[2] = False
    donor = prepare_acs_bedroom_donor(frame, household_mask=mask)
    assert "synthetic-2" not in donor["SERIALNO"].tolist()
    assert 99 not in donor["bedrooms"].tolist()
    assert donor.set_index("SERIALNO").loc["synthetic-0", "rent_rank"] == pytest.approx(
        1 / 6
    )


@pytest.mark.parametrize("source_year", [2022, 2023, np.nan])
def test_donor_cross_checks_available_source_year_evidence(source_year):
    frame = _acs()
    person = frame.table("person").copy()
    person["source_year"] = 2024.0
    valid = _replace(frame, "person", person)
    pd.testing.assert_frame_equal(
        prepare_acs_bedroom_donor(valid), prepare_acs_bedroom_donor(frame)
    )
    person.loc[person["person_household_id"] == 3, "source_year"] = source_year
    invalid = _replace(frame, "person", person)
    with pytest.raises(ValueError, match="source_year 2024"):
        prepare_acs_bedroom_donor(invalid)
    # An excluded household supplies neither training rows nor year evidence.
    mask = np.ones(8, dtype=bool)
    mask[2] = False
    pd.testing.assert_frame_equal(
        prepare_acs_bedroom_donor(invalid, household_mask=mask),
        prepare_acs_bedroom_donor(valid, household_mask=mask),
    )


@pytest.mark.parametrize(
    ("column", "value"), [("FBDSP", 2), ("BDSP", -1), ("BDSP", 100), ("BDSP", 1.5)]
)
def test_donor_rejects_invalid_allocation_or_count_domains(column, value):
    frame = _acs()
    household = frame.table("household").copy()
    household[column] = household[column].astype("float64")
    household.loc[2, column] = value
    with pytest.raises(ValueError, match=column):
        prepare_acs_bedroom_donor(_replace(frame, "household", household))


def test_training_has_separate_renter_rank_conditioning_and_no_rent_draw(
    spy_classifier,
):
    fitted, drawn = spy_classifier
    donor = prepare_acs_bedroom_donor(_acs())
    before = _cps()
    result = with_cps_bedrooms(before, donor, seed=42)

    assert len(fitted) == 2
    renter_fit = next(row for row in fitted if (row[0]["tenure"] == 2).all())
    nonrenter_fit = next(row for row in fitted if (row[0]["tenure"] != 2).all())
    assert {"rent_rank", "rent_missing"} <= set(renter_fit[1])
    assert not {"rent_rank", "rent_missing"}.intersection(nonrenter_fit[1])
    recipient = next(row for row in drawn if (row[0]["tenure"] == 2).all())
    missing = recipient[0]["rent_missing"].astype(bool)
    assert missing.sum() == 1
    assert recipient[0].loc[missing, "rent_rank"].tolist() == [0.5]
    np.testing.assert_allclose(recipient[0]["rent_rank"], renter_fit[0]["rent_rank"])
    # The native rent amount is an input to the rank; this stage never changes
    # or invokes the separate rent imputation's draw stream.
    pd.testing.assert_frame_equal(result.table("person"), before.table("person"))
    assert module.CPS_BEDROOM_DRAW_SALT == "cps_bedrooms_from_acs_2024"
    keys = before.table("household")["household_source_id"].to_numpy()
    expected_uniforms = stable_identity_uniforms(
        keys, seed=42, salt=module.CPS_BEDROOM_DRAW_SALT
    )
    actual = result.table("household")["bedrooms"].to_numpy()
    for call in drawn:
        features, uniforms, probabilities, classes = call
        rows = np.arange(5) if (features["tenure"] == 2).all() else np.arange(5, 8)
        assert np.unique(probabilities[:, 0]).size > 1
        np.testing.assert_array_equal(uniforms, expected_uniforms[rows])
        np.testing.assert_array_equal(
            actual[rows], classes[inverse_cdf_draw(probabilities, uniforms)]
        )
        assert set(actual[rows]) <= set(classes)


def test_draw_preserves_observed_values_cohort_weights_and_metadata(spy_classifier):
    frame = _cps()
    household = frame.table("household").copy()
    household["bedrooms"] = [
        99.0,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
    ]
    before = _replace(frame, "household", household)
    mask = np.array([True, True, False, True, False, True, True, False])
    result = with_cps_bedrooms(
        before, prepare_acs_bedroom_donor(_acs()), seed=3, household_mask=mask
    )

    assert result.table("household")["bedrooms"].iloc[0] == 99
    assert result.table("household")["bedrooms"].iloc[[2, 4, 7]].isna().all()
    assert result.table("household")["bedrooms"].iloc[[1, 3, 5, 6]].notna().all()
    pd.testing.assert_frame_equal(
        result.table("household").drop(columns="bedrooms"),
        before.table("household").drop(columns="bedrooms"),
    )
    for entity in before.entities:
        if entity != "household":
            pd.testing.assert_frame_equal(result.table(entity), before.table(entity))
    np.testing.assert_array_equal(
        result.weights_for("household").values, before.weights_for("household").values
    )
    assert result.weights_for("household").kind == before.weights_for("household").kind
    assert result.metadata == before.metadata
    pd.testing.assert_series_equal(result.strata, before.strata)
    # The completed first household still belongs to the rank denominator.
    renter_features = next(
        call[0] for call in spy_classifier[1] if (call[0]["tenure"] == 2).all()
    )
    np.testing.assert_allclose(renter_features["rent_rank"], [2 / 3, 0.5])


def _permuted(frame: Frame) -> Frame:
    tables = {
        entity: frame.table(entity).iloc[::-1].copy() for entity in frame.entities
    }
    # Frame requires sorted structural group IDs. Relabel those IDs while
    # reversing logical rows; source keys and all observed values stay attached.
    for entity in frame.schema.group_entities:
        column = frame.schema.id_column(entity)
        old = tables[entity][column].to_numpy()
        new = np.sort(old)
        tables[entity][column] = new
        membership = frame.schema.membership_column(entity)
        tables["person"][membership] = tables["person"][membership].map(
            dict(zip(old, new, strict=True))
        )
    return Frame(
        tables,
        frame.schema,
        {
            "household": Weights(
                frame.weights_for("household").values[::-1], WeightKind.DESIGN
            )
        },
        frame.strata.iloc[::-1],
        metadata=frame.metadata,
    )


def test_household_person_and_donor_order_do_not_change_draws(spy_classifier):
    donor = prepare_acs_bedroom_donor(_acs())
    shuffled_donor = prepare_acs_bedroom_donor(_permuted(_acs()))
    pd.testing.assert_frame_equal(
        donor.reset_index(drop=True), shuffled_donor.reset_index(drop=True)
    )
    before = _cps()
    original = with_cps_bedrooms(before, donor, seed=19)
    reordered = with_cps_bedrooms(_permuted(before), donor.iloc[::-1], seed=19)
    pd.testing.assert_series_equal(
        original.table("household")
        .set_index("household_source_id")["bedrooms"]
        .sort_index(),
        reordered.table("household")
        .set_index("household_source_id")["bedrooms"]
        .sort_index(),
    )


def test_remapping_structural_ids_keeps_source_identity_draws(spy_classifier):
    before = _cps()
    household = before.table("household").copy()
    household["household_id"] += 10_000
    person = before.table("person").copy()
    person["person_household_id"] += 10_000
    tables = {entity: before.table(entity) for entity in before.entities}
    tables.update({"person": person, "household": household})
    remapped = Frame(
        tables,
        before.schema,
        {"household": before.weights_for("household")},
        before.strata,
    )
    donor = prepare_acs_bedroom_donor(_acs())
    original = with_cps_bedrooms(before, donor, seed=23)
    changed = with_cps_bedrooms(remapped, donor, seed=23)
    np.testing.assert_array_equal(
        original.table("household")["bedrooms"], changed.table("household")["bedrooms"]
    )


@pytest.mark.parametrize(
    "bad_keys", [np.ones(8, dtype=np.int64), np.arange(101, 109, dtype=float)]
)
def test_draw_refuses_ambiguous_or_dtype_changed_source_keys(spy_classifier, bad_keys):
    frame = _cps()
    household = frame.table("household").copy()
    household["household_source_id"] = bad_keys
    with pytest.raises((TypeError, ValueError)):
        with_cps_bedrooms(
            _replace(frame, "household", household),
            prepare_acs_bedroom_donor(_acs()),
            seed=3,
        )


def test_real_classifier_draws_stay_in_each_training_support(monkeypatch):
    def small_classifier(**kwargs):
        kwargs["boosted_weight"] = 1.0
        kwargs["boosted"] = BoostedClassifierSettings(
            max_iter=3, min_samples_leaf=1, early_stopping=False
        )
        return CategoricalClassifier(**kwargs)

    monkeypatch.setattr(module, "CategoricalClassifier", small_classifier)
    donor = prepare_acs_bedroom_donor(_acs())
    first = with_cps_bedrooms(_cps(), donor, seed=7)
    second = with_cps_bedrooms(_cps(), donor.iloc[::-1], seed=7)
    pd.testing.assert_frame_equal(first.table("household"), second.table("household"))
    result = first.table("household")["bedrooms"]
    assert set(result.iloc[:5]) <= {0, 1, 2, 3, 99}
    assert set(result.iloc[5:]) <= {4, 5, 6}

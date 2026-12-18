"""The sign gate is regularised and stops boosting on held-out rows (microcosm#2040).

With scikit-learn's default classifier (31 leaves, no penalty, 100 rounds, early
stopping only above 10,000 rows) the gate memorised a small donor's rows, and a
cross-fitted calibration then pulled every row's log-odds toward the class
rate, so groups that the predictors separate drew too close together. These
tests pin the rule that replaced it: the gate takes the shared regularised
classifier's settings, with a leaf minimum that lets a small donor's trees grow
their leaves; its held-out rows are whole groups and never a class's only rows;
and a donor with a one-row class fits at any size.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.fit import GateOutcome, RegimeGatedQRF
from microcosm.fit.categorical import BoostedClassifierSettings
from microcosm.fit.qrf import (
    _GATE_MIN_LEAF_FLOOR,
    _GATE_ROUNDS_WITHOUT_VALIDATION,
    _GATE_SETTINGS,
    _GATE_VALIDATION_FOLDS,
    _fit_gate_classifier,
    _gate_leaf_minimum,
    _gate_validation,
    _make_gate,
)

PROPERTY = settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


def test_the_gate_takes_the_shared_classifier_settings() -> None:
    """One regularised classifier for the family: the gate's settings are its defaults."""
    assert dataclasses.asdict(_GATE_SETTINGS) == dataclasses.asdict(
        BoostedClassifierSettings()
    )
    assert _GATE_VALIDATION_FOLDS == 5
    params = _make_gate(3, 10_000).get_params()
    for name in (
        "learning_rate",
        "max_leaf_nodes",
        "min_samples_leaf",
        "l2_regularization",
        "n_iter_no_change",
        "max_iter",
    ):
        assert params[name] == getattr(_GATE_SETTINGS, name), name
    assert params["early_stopping"] is True
    assert params["random_state"] == 3
    fixed = _make_gate(3, 10_000, stop_early=False).get_params()
    assert fixed["early_stopping"] is False
    assert fixed["max_iter"] == _GATE_ROUNDS_WITHOUT_VALIDATION
    assert _make_gate(3, 150).get_params()["min_samples_leaf"] == 10


@PROPERTY
@given(fitted_rows=st.integers(0, 100_000))
def test_the_leaf_minimum_lets_a_small_donor_s_trees_grow_their_leaves(
    fitted_rows,
) -> None:
    """The settings' leaf minimum where the rows hold every leaf at it, else less."""
    leaf = _gate_leaf_minimum(fitted_rows)
    leaves = _GATE_SETTINGS.max_leaf_nodes
    assert _GATE_MIN_LEAF_FLOOR <= leaf <= _GATE_SETTINGS.min_samples_leaf
    if fitted_rows >= leaves * _GATE_SETTINGS.min_samples_leaf:
        assert leaf == _GATE_SETTINGS.min_samples_leaf
    elif fitted_rows >= leaves * _GATE_MIN_LEAF_FLOOR:
        assert leaf * leaves <= fitted_rows < (leaf + 1) * leaves
    else:
        assert leaf == _GATE_MIN_LEAF_FLOOR
    assert _gate_leaf_minimum(fitted_rows + 1) >= leaf


def test_a_small_donor_s_gate_splits_off_a_small_group_its_predictors_mark() -> None:
    """A few hundred rows: a marked group of 25 all of one class draws that class.

    With 40 rows to a leaf the trees could not split the group off, and every
    row drew about the class rate (microcosm#2040's small WAS gate).
    """
    for seed in range(5):
        rng = np.random.default_rng(seed)
        features = rng.normal(size=(186, 4))
        marked = np.zeros(186, dtype=bool)
        marked[rng.permutation(186)[:25]] = True
        features[:, 0] = marked
        labels = np.where(marked, 1, (rng.random(186) < 0.05).astype(int))
        weights = rng.uniform(0.5, 2.0, 186)
        gate = _fit_gate_classifier(seed, features, labels, weights)
        held = _gate_validation(labels, weights, seed)
        assert held is not None
        assert gate.get_params()["min_samples_leaf"] < 40
        probability = gate.predict_proba(features)[:, 1]
        assert probability[marked].mean() > 0.8, seed
        assert probability[~marked].mean() < 0.1, seed


@PROPERTY
@given(
    seed=st.integers(0, 2**31 - 2),
    n=st.integers(2, 400),
    classes=st.integers(2, 3),
    thin=st.integers(1, 6),
    group_size=st.integers(1, 4),
    weighted=st.booleans(),
)
def test_held_out_rows_are_whole_groups_and_never_a_class_s_only_rows(
    seed, n, classes, thin, group_size, weighted
) -> None:
    """Every class keeps fitted weight, groups stay whole, thin classes stay fitted."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, classes - 1, n)
    labels[rng.permutation(n)[: min(thin, n)]] = classes - 1  # a thin class
    groups = rng.permutation(np.arange(n) // group_size)
    weights = rng.uniform(0.0, 2.0, n) * (rng.random(n) < 0.9) if weighted else None
    held = _gate_validation(labels, weights, seed, groups)
    if held is None:
        return
    fitted = ~held
    assert held.any() and fitted.any()
    assert set(groups[held]).isdisjoint(groups[fitted])
    for value in np.unique(labels):
        members = fitted & (labels == value)
        assert (members.sum() if weights is None else weights[members].sum()) > 0
        if len(np.unique(groups[labels == value])) < _GATE_VALIDATION_FOLDS:
            # Dealing fills the first folds first: a class in fewer groups than
            # folds never reaches the held-out one.
            assert not (held & (labels == value)).any()
    if weights is not None:
        assert weights[held].sum() > 0


@PROPERTY
@given(seed=st.integers(0, 2**31 - 2), n=st.integers(50, 2_000))
def test_held_out_rows_are_about_a_fifth_of_a_common_class(seed, n) -> None:
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.5).astype(int)
    held = _gate_validation(labels, None, seed)
    assert held is not None
    for value in (0, 1):
        members = labels == value
        assert abs(int(held[members].sum()) - members.sum() / 5) <= 1


def test_the_gate_is_fitted_on_the_rows_it_does_not_hold_out() -> None:
    rng = np.random.default_rng(5)
    features = rng.normal(size=(600, 3))
    labels = (features[:, 0] + rng.normal(0.0, 1.0, 600) > 0).astype(int)
    weights = rng.uniform(0.5, 2.0, 600)
    gate = _fit_gate_classifier(11, features, labels, weights)
    held = _gate_validation(labels, weights, 11)
    assert held is not None
    fitted = ~held
    direct = _make_gate(11, int(fitted.sum())).fit(
        features[fitted],
        labels[fitted],
        sample_weight=weights[fitted],
        X_val=features[held],
        y_val=labels[held],
        sample_weight_val=weights[held],
    )
    np.testing.assert_array_equal(
        gate.predict_proba(features), direct.predict_proba(features)
    )
    assert gate.n_iter_ < _GATE_SETTINGS.max_iter


def test_a_gate_without_usable_held_out_rows_boosts_a_fixed_count() -> None:
    features = np.arange(4.0)[:, None]
    labels = np.array([0, 0, 1, 1])
    assert _gate_validation(labels, None, 0) is None
    gate = _fit_gate_classifier(0, features, labels, None)
    assert gate.n_iter_ == _GATE_ROUNDS_WITHOUT_VALIDATION


def test_a_one_row_class_fits_beside_ten_thousand_rows() -> None:
    """scikit-learn's own early stopping split refuses a one-row class above 10,000 rows."""
    rng = np.random.default_rng(2)
    n = 12_000
    x = rng.normal(size=n)
    target = np.where(
        x + rng.normal(0.0, 1.0, n) > 0.5, rng.lognormal(0.0, 1.0, n), 0.0
    )
    target[0] = -5.0  # the only negative row
    frame = pd.DataFrame({"x": x, "z": rng.normal(size=n), "target": target})
    frame["weight"] = rng.uniform(1.0, 3.0, n)
    fitted = RegimeGatedQRF(n_estimators=2, seed=4).fit(
        frame, ["x", "z"], ["target"], weights="weight"
    )
    gate = fitted._target_models["target"].gate
    assert set(np.asarray(gate.classes_).tolist()) == {-1, 0, 1}
    assert fitted.gate_outcomes() == {"target": GateOutcome.IN_SAMPLE}

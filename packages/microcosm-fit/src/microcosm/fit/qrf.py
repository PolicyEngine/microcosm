"""The canonical conditional model: a regime-gated, chained, weighted QRF.

This is Microcosm's from-scratch regime-gated QRF imputer, implemented against
the :class:`~microcosm.frame.Frame`. Three ideas combine:

**Weighted bootstrap (forests only).** The forests get no ``sample_weight``;
weights are materialized *into the data* instead. Before each forest is grown,
training rows are drawn with replacement with probability proportional to
weight (:func:`_weighted_bootstrap`), so the leaf distributions reflect the
weighted population and a weighted fit shifts the draws. quantile-forest 1.4
used a ``sample_weight`` only to grow the trees and to leave zero-weight rows
out of the leaves, so passing one would not have shifted the draws.
quantile-forest 1.5 can weight the draws itself, but the forests keep this
resample, whose draws the recorded output digests and parity fixtures pin.

**Regime gates.** A numeric target's sign support — which of
{negative, zero, positive} appear in training — defines its *regime*. A single
regressor over a zero-inflated or sign-mixed target either loses a tail (the
"fit on ``y > 0``" pattern drops the negatives) or interpolates across the zero
crossing (predicting values in the empty gap between the negative and positive
clusters). So a classifier gates each row into its sign class, and a separate
forest models the magnitude within each nonzero sign. Regime detection is
**structural**: it reads the unweighted support, because which signs *exist* is
a fact about the variable, not about the population's weighting. The gate is
weighted *directly* by ``sample_weight`` — which the histogram classifier
honors exactly — **not** by the forests' bootstrap: an n-of-n weighted
resample would delete a vanishingly rare sign class outright (a positive row at
weight 1 among thousands of zeros at weight 50 is drawn with probability ~4e-5),
collapsing the gate to a single class that can never draw the missing sign.
A gate is calibrated on its own training rows only, unless the model is built
with ``gate_calibration="cross_fitted"`` (:class:`GateCalibration`): then it is
a gate per fold, mapped by a calibration fitted on their out-of-fold scores, so
a rare class is drawn at its rate on rows the gate was not fitted to. The rate
balance is exact on the pooled out-of-fold donor scores, not on any recipient
set, and in a chain a sign that changes moves later targets' amounts through
their predictors although the forests and the draw uniforms are the same.

**Chaining.** Targets are imputed sequentially; each conditions on the
predictors plus the targets already drawn, so the joint structure across
targets survives (sequential / chained-equations imputation).

Draws sample the weighted conditional: a quantile ``q ~ Uniform(0, 1)`` is drawn
per row from the model's seeded RNG and the forest is queried at it, so over
rows the draws reproduce the (weighted) conditional distribution, not a point
estimate.

The model has two front doors. Fitting on a :class:`~microcosm.frame.Frame`
resolves the owning entity and its typed weights (design by default). Fitting
on a plain :class:`pandas.DataFrame` — for use outside a microcosm stack —
requires the weights explicitly (a weight column name, a weight vector, or
``weights="none"``), because a bare table has no typed weights to default to.
Past that resolution the two paths are the same model.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import numbers
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import joblib
import numpy as np
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor
from sklearn.ensemble import HistGradientBoostingClassifier

from microcosm.fit.categorical import BoostedClassifierSettings
from microcosm.fit.model import (
    DESIGN_WEIGHTS,
    WeightSpec,
    dataframe_fit_columns,
    duplicated_column_labels,
    predictors_targets_entity,
    resolve_dataframe_fit_weights,
    resolve_fit_weights,
    resolved_weight_kind,
    validated_integer,
)
from microcosm.frame import Frame

__all__ = [
    "RegimeGatedQRF",
    "FittedRegimeGatedQRF",
    "QRFChainState",
    "QRFChainStepResult",
    "Regime",
    "GateCalibration",
    "GateOutcome",
    "GateLevelFit",
    "gate_level_settings",
    "DEFAULT_N_ESTIMATORS",
    "DEFAULT_ZERO_ATOL",
]

#: Default number of trees per forest. Enough for stable leaf distributions on
#: the pool sizes this operator targets, small enough for fast CI fits.
DEFAULT_N_ESTIMATORS = 100

#: Absolute tolerance for "equals zero" in regime detection. A magnitude at or
#: below this counts as a structural zero (the gate's zero class).
DEFAULT_ZERO_ATOL = 1e-6


class GateCalibration:
    """How a sign gate's class probabilities are calibrated.

    A row's sign class is drawn by placing its uniform on the gate's class
    probabilities, so the share of rows drawn into a class is the gate's mean
    probability of that class over those rows. Exposed as constants, like
    :class:`Regime`, so a caller names its choice.
    """

    #: The gate as fitted: one boosted classifier, calibrated only on its own
    #: training rows. Boosting fits a rare class's training rows closely, so on
    #: rows it was not fitted to (every recipient) its mean probability of the
    #: rare class can fall short of the class's weighted rate.
    IN_SAMPLE = "in_sample"
    #: Calibrated out of fold: the training rows are cut into folds stratified
    #: by class, and a gate fitted the same way on all but one fold scores the
    #: fold it left out. One weighted fit of a slope and a per-class offset on
    #: those out-of-fold scores (Platt scaling, for two classes) maps every fold
    #: gate's log-probabilities, and a row's probability is the mean of the
    #: mapped fold gates. Each fold gate is mapped where it is calibrated, on
    #: rows it was not fitted to, and the mapped out-of-fold probabilities'
    #: weighted mean equals each class's weighted rate on those donor rows.
    #: With ``groups``, whole groups (households) are dealt across the folds.
    #: A target that cannot be cross-fitted keeps the in-sample gate, and
    #: :meth:`FittedRegimeGatedQRF.gate_outcomes` says which (:class:`GateOutcome`).
    CROSS_FITTED = "cross_fitted"
    #: Cross-fitted as above, with each fold gate fitted on class-balanced
    #: weights: every class's weights are scaled to the same total, so a class
    #: that holds a hundredth of a percent of the weight still shapes the
    #: gate's ranking of rows. The calibration is unchanged and is fitted on
    #: the rows' own weights, so the mapped out-of-fold probabilities' weighted
    #: mean still equals each class's weighted rate: the fold gates say which
    #: rows, the calibration says how many (microcosm#1276). Scored on its own
    #: training rows, as a sampled rung's or a synthetic fixture's in-sample
    #: location may score it, a balanced gate draws a rare class well under its
    #: rate, further under than a ``cross_fitted`` one: the rate holds out of
    #: fold and on fresh rows, not on the rows the fold gates were fitted to.
    CROSS_FITTED_BALANCED = "cross_fitted_balanced"


_CROSS_FITTED_CALIBRATIONS = frozenset(
    {GateCalibration.CROSS_FITTED, GateCalibration.CROSS_FITTED_BALANCED}
)
_GATE_CALIBRATIONS = frozenset({GateCalibration.IN_SAMPLE}) | _CROSS_FITTED_CALIBRATIONS


class GateOutcome:
    """The calibration a fitted sign gate actually has.

    :meth:`FittedRegimeGatedQRF.gate_outcomes` names one per gated target, so a
    stage can record where a cross-fitted request could not be met.
    """

    #: The model asked for the in-sample gate.
    IN_SAMPLE = "in_sample"
    #: Cross-fitted and calibrated out of fold.
    CROSS_FITTED = "cross_fitted"
    #: Asked cross-fitted, but a class has fewer rows (or groups) than folds,
    #: so it cannot be in every fold: the in-sample gate.
    THIN_CLASS = "in_sample_thin_class"
    #: Asked cross-fitted, but a fold's training rows carry no weight for a
    #: class, so its fold gate could not learn it: the in-sample gate.
    WEIGHTLESS_FOLD = "in_sample_weightless_fold"
    #: Cross-fitted, but the calibration's rate balance could not be met (or the
    #: out-of-fold ranking was worse than none): every row gets the weighted
    #: class rates.
    CLASS_RATES = "cross_fitted_class_rates"


class GateLevelFit:
    """What a cross-fitted gate's level calibration (``gate_level_columns``) came to.

    :meth:`FittedRegimeGatedQRF.gate_level_reports` names one per target whose
    gate was cross-fitted with level columns, beside the levels it offset or
    tried, each column's reference level and the levels too thin for offsets of
    their own, so a receipt shows a level fit that was tried and dropped.
    """

    #: Every supported level holds offsets of its own.
    OFFSETS = "offsets"
    #: No declared level has enough rows of every sign class: the calibration
    #: without levels.
    NO_SUPPORTED_LEVEL = "no_supported_level"
    #: The fit with levels missed its balance, or its slope fell below zero:
    #: the calibration without levels, so no level is offset.
    BALANCE_NOT_MET = "balance_not_met"


#: Largest gap, in probability, between a calibrated class's weighted
#: out-of-fold mean and its weighted rate that the balance check accepts.
_GATE_BALANCE_TOLERANCE = 1e-6

#: Folds of a cross-fitted gate calibration.
_GATE_CROSS_FIT_FOLDS = 5

#: The smallest positive float, so a class probability of zero has a finite log.
_TINY = np.finfo(np.float64).tiny

#: Rows of every sign class a predictor level needs before a cross-fitted
#: gate's calibration gives it offsets of its own (``gate_level_columns``); a
#: thinner level keeps its column's reference offsets.
_GATE_LEVEL_MIN_ROWS = 30

#: Ridge on the level offsets, in units of the calibration's mean-one weights.
#: Each column's heaviest level is the reference (a one-hot categorical's
#: columns count as one column), so the offsets are identified without it. It
#: only keeps the solve finite where levels of two columns mark the same rows,
#: and it is far below any level's weight, so each level's balance holds to
#: well within :data:`_GATE_LEVEL_BALANCE_TOLERANCE`.
_GATE_LEVEL_RIDGE = 1e-10

#: Largest gap, in probability, between a calibrated class's weighted
#: out-of-fold mean and its weighted rate within one offset level that the
#: level calibration's balance check accepts (the ridge leaves a small gap).
_GATE_LEVEL_BALANCE_TOLERANCE = 1e-5


def gate_level_settings() -> dict[str, float | int]:
    """The level calibration's fixed settings, for a receipt beside its outcomes."""

    return {
        "min_rows_per_sign_class": _GATE_LEVEL_MIN_ROWS,
        "ridge": _GATE_LEVEL_RIDGE,
        "balance_tolerance": _GATE_LEVEL_BALANCE_TOLERANCE,
    }


class Regime:
    """Sign-support regime labels for a numeric target.

    The label records which sign classes appear in the (unweighted) training
    support and therefore which gate + forests the target needs. Exposed as
    constants so callers can match on a fitted model's regimes without magic
    strings.
    """

    #: Negative, zero, and positive all present: a three-way sign gate plus a
    #: positive-magnitude and a negative-magnitude forest.
    THREE_SIGN = "three_sign"
    #: Zero and positive only: a zero-vs-positive gate plus a positive forest.
    ZERO_INFLATED_POSITIVE = "zero_inflated_positive"
    #: Zero and negative only: a zero-vs-negative gate plus a negative forest.
    ZERO_INFLATED_NEGATIVE = "zero_inflated_negative"
    #: Both signs, no zeros: a sign gate plus a forest per sign.
    SIGN_ONLY = "sign_only"
    #: Strictly positive: one forest, no gate.
    POSITIVE_ONLY = "positive_only"
    #: Strictly negative: one forest, no gate.
    NEGATIVE_ONLY = "negative_only"
    #: Constant zero in training: every draw is exactly zero, no model.
    DEGENERATE_ZERO = "degenerate_zero"


def _check_zero_atol(value: object) -> None:
    """Refuse a zero tolerance that is not a finite real ``>= 0``.

    Every sign comparison reads the tolerance (``|y| <= zero_atol`` is zero,
    ``y > zero_atol`` positive, ``y < -zero_atol`` negative), so a bad one
    silently changes the regime: NaN makes all three comparisons false, which
    detects positive data as degenerate zero and draws zeros; positive
    infinity calls every finite value zero; a negative tolerance calls no
    value zero and puts every value within its magnitude of zero in both sign
    classes, so all-zero data detects as sign-only and the sign labels call 0
    and 0.5 negative at a tolerance of -1. The check converts nothing: an
    integer is finite and is compared as it is, so a caller's comparisons
    keep its exact value.

    Raises:
        TypeError: If ``value`` is not a real number, or is a boolean.
        ValueError: If ``value`` is NaN, infinite or negative.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"zero_atol must be a real number, got {value!r} ({type(value).__name__})."
        )
    if isinstance(value, numbers.Integral):
        valid = value >= 0
    else:
        tolerance = float(value)
        valid = math.isfinite(tolerance) and tolerance >= 0.0
    if not valid:
        raise ValueError(
            f"zero_atol must be finite and >= 0, got {value!r}: every sign "
            "comparison reads it, so a NaN, infinite or negative tolerance "
            "silently changes which values count as zero (NaN or positive "
            "infinity would fit positive data as degenerate zero and draw zeros)."
        )


def detect_regime(y: np.ndarray, *, zero_atol: float) -> str:
    """Classify a target's training support into a :class:`Regime`.

    A sign class counts as present when at least one training value falls in it.
    Detection is unweighted on purpose: the *existence* of a sign is structural,
    a property of the variable, not of the population the weights describe.

    Args:
        y: Training target values.
        zero_atol: Magnitudes at or below this are zeros; finite and ``>= 0``.

    Returns:
        One of the :class:`Regime` label constants.

    Raises:
        TypeError, ValueError: If ``zero_atol`` is not a finite real ``>= 0``.
    """
    _check_zero_atol(zero_atol)
    if y.size == 0:
        return Regime.DEGENERATE_ZERO
    has_zero = bool((np.abs(y) <= zero_atol).any())
    has_pos = bool((y > zero_atol).any())
    has_neg = bool((y < -zero_atol).any())

    if has_pos and has_neg and has_zero:
        return Regime.THREE_SIGN
    if has_pos and has_neg:
        return Regime.SIGN_ONLY
    if has_pos and has_zero:
        return Regime.ZERO_INFLATED_POSITIVE
    if has_neg and has_zero:
        return Regime.ZERO_INFLATED_NEGATIVE
    if has_pos:
        return Regime.POSITIVE_ONLY
    if has_neg:
        return Regime.NEGATIVE_ONLY
    return Regime.DEGENERATE_ZERO


def _validate_targets_finite(table: pd.DataFrame, targets: list[str]) -> None:
    """Raise unless every target column is entirely finite.

    A NaN target is the silent corruption this guards against: the sign labels
    (``y > zero_atol`` / ``y < -zero_atol``) are both ``False`` for NaN, so a
    NaN row is relabeled to the *zero* class — a missing value masquerading as a
    structural zero, NaN-blind. The model has no notion of missingness, so the
    only sound contract is to require finite targets and refuse otherwise,
    naming the offending column and its NaN count so the caller can find it.

    Predictors are not checked by this target-specific helper. Missing-feature
    semantics belong to the calling workflow; complete-case callers must filter
    them before fit. A forest fit refuses a NaN predictor
    (:func:`_refuse_missing_predictors`), but the sign classifier accepts one,
    so a missing value in a row no forest is grown on (a zero target, say) is
    not refused, as before quantile-forest 1.5.

    Args:
        table: The entity table the fit reads targets from.
        targets: Target column names.

    Raises:
        ValueError: If any target column contains non-finite values. The message
            names the first offending column and its NaN/inf count.
    """
    for target in targets:
        values = table[target].to_numpy(dtype=np.float64)
        non_finite = int((~np.isfinite(values)).sum())
        if non_finite:
            raise ValueError(
                f"Target column {target!r} contains {non_finite} non-finite "
                f"value(s) (NaN/inf) out of {len(values)}. A NaN target would be "
                "silently relabeled to the zero class (the sign labels are "
                "NaN-blind); fit requires finite targets. Drop or impute the "
                f"missing {target!r} values before fitting."
            )


def _weighted_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize weights by importance-resampling the training rows.

    Draws ``len(x)`` rows with replacement with probability proportional to
    weight, so the resampled data carries the weighted distribution. With
    ``weights=None`` the data is returned unchanged (the explicit unweighted
    path). This is the operative half of the weighting fix: it is what makes
    leaf distributions — and the values drawn from them — weighted.

    Args:
        x: Feature matrix, one row per training record.
        y: Target vector aligned with ``x``.
        weights: Per-row weights (non-negative, not all zero), or ``None`` to
            return the data unchanged.
        rng: Seeded generator the resample draws from.

    Returns:
        ``(x_resampled, y_resampled)`` with the same row count as the input.

    Raises:
        ValueError: If the weights carry no positive mass, so there is no
            distribution to resample from (``_fit_target`` refuses that case
            first, naming the target and its sign).
    """
    if weights is None:
        return x, y
    total = float(weights.sum())
    if not total > 0.0:
        raise ValueError(
            "A weighted forest needs rows with positive weight to resample; "
            f"these {len(x)} rows carry a total weight of {total!r}."
        )
    probabilities = weights / total
    selected = rng.choice(len(x), size=len(x), replace=True, p=probabilities)
    return x[selected], y[selected]


#: The sign gate's boosting settings: the shared regularised classifier's,
#: the defaults of :class:`~microcosm.fit.categorical.BoostedClassifierSettings`,
#: which are held only there. Every QRF stage hashes that module with this one
#: (the UK graph's QRF modules, the US seed protocol's QRF kernel modules), so
#: an edit to the defaults re-keys every QRF stage (microcosm#2180).
#: scikit-learn's own defaults (31 leaves, no penalty, 100 rounds, early
#: stopping only above 10,000 rows) let a gate memorise a small donor's rows:
#: out of fold such a gate ranks rows worse than a smaller one, and a
#: cross-fitted calibration then pulls every row's log-odds toward the class
#: rate, so groups that the predictors separate draw too close together
#: (microcosm#2040).
_GATE_SETTINGS = BoostedClassifierSettings()

#: Folds a gate's rows are dealt to when it holds rows out to stop its
#: boosting early. The last fold is held out: at the settings' validation
#: fraction, a fifth of the rows.
_GATE_VALIDATION_FOLDS = round(1.0 / _GATE_SETTINGS.validation_fraction)

#: Boosting rounds of a gate with no usable held-out rows (too few rows, or
#: held-out rows that carry no weight): scikit-learn's default count.
_GATE_ROUNDS_WITHOUT_VALIDATION = 100

#: The fewest rows a gate's leaf holds, however small the donor.
_GATE_MIN_LEAF_FLOOR = 5


def _gate_leaf_minimum(fitted_rows: int) -> int:
    """The fewest rows a leaf of a gate fitted on ``fitted_rows`` rows holds.

    The settings' minimum where the donor is large enough for a tree to grow
    the settings' leaf count at that minimum; below that, the fitted rows
    divided by the leaf count, so a tree can still grow every leaf; never
    fewer than :data:`_GATE_MIN_LEAF_FLOOR`. With 40 rows to a leaf, a donor
    of a few hundred rows grows trees of two or three leaves. A small group of
    rows that the predictors pick out and that all share one class then cannot
    be split off, and the gate draws the class rate for every row
    (microcosm#2040).
    """
    settings = _GATE_SETTINGS
    return int(
        min(
            settings.min_samples_leaf,
            max(_GATE_MIN_LEAF_FLOOR, fitted_rows // settings.max_leaf_nodes),
        )
    )


def _make_gate(
    seed: int, fitted_rows: int, *, stop_early: bool = True
) -> HistGradientBoostingClassifier:
    """Build the sign-gate classifier for a fit on ``fitted_rows`` rows, unfitted.

    A histogram gradient-boosted classifier; on the zero-inflated PolicyEngine
    targets this calibrates the zero/nonzero probability better than a small
    random forest, which matters because the gate's probability *is* the share
    of draws that come out zero. It is regularised (:data:`_GATE_SETTINGS`),
    with the leaf minimum :func:`_gate_leaf_minimum` gives for its rows.
    With ``stop_early`` it stops its boosting on the held-out rows that
    :func:`_fit_gate_classifier` gives its fit; without, it boosts
    :data:`_GATE_ROUNDS_WITHOUT_VALIDATION` rounds. Fit gates through
    :func:`_fit_gate_classifier`.
    """
    settings = _GATE_SETTINGS
    return HistGradientBoostingClassifier(
        learning_rate=settings.learning_rate,
        max_leaf_nodes=settings.max_leaf_nodes,
        min_samples_leaf=_gate_leaf_minimum(fitted_rows),
        l2_regularization=settings.l2_regularization,
        early_stopping=stop_early,
        validation_fraction=settings.validation_fraction,
        n_iter_no_change=settings.n_iter_no_change,
        max_iter=settings.max_iter if stop_early else _GATE_ROUNDS_WITHOUT_VALIDATION,
        random_state=seed,
    )


def _gate_validation(
    labels: np.ndarray,
    weights: np.ndarray | None,
    seed: int,
    groups: np.ndarray | None = None,
) -> np.ndarray | None:
    """The rows a gate holds out to stop its boosting early, or ``None``.

    The rows are dealt round :data:`_GATE_VALIDATION_FOLDS` folds by class
    (:func:`_stratified_folds`, whole groups with ``groups``) and the last
    fold is held out. Dealing fills the first folds first, so a class with
    fewer rows (groups) than folds stays wholly in the rows the gate is fitted
    on, and with groups no household sits on both sides. ``None`` where the
    held-out or the fitted rows would be empty, the fitted rows would carry no
    weight for some class, or the held-out rows would carry no weight.
    """
    folds = _stratified_folds(
        labels, _GATE_VALIDATION_FOLDS, np.random.default_rng(seed), groups
    )
    held = folds == _GATE_VALIDATION_FOLDS - 1
    fitted = ~held
    if not held.any() or not fitted.any():
        return None
    for value in np.unique(labels):
        members = fitted & (labels == value)
        carried = members.sum() if weights is None else weights[members].sum()
        if not carried > 0:
            return None
    if weights is not None and not weights[held].sum() > 0:
        return None
    return held


def _fit_gate_classifier(
    seed: int,
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None,
    groups: np.ndarray | None = None,
) -> HistGradientBoostingClassifier:
    """Fit a sign gate, stopping its boosting early on held-out rows.

    The held-out rows (:func:`_gate_validation`) only stop the boosting: the
    gate's trees are fitted on the other rows. Where no held-out rows can be
    used, the gate is fitted on every row for a fixed number of rounds
    (:func:`_make_gate`).
    """
    held = _gate_validation(labels, weights, seed, groups)
    # scikit-learn's threads change the process's warning filters (_fit_forest).
    with warnings.catch_warnings():
        if held is None:
            return _make_gate(seed, len(labels), stop_early=False).fit(
                features, labels, sample_weight=weights
            )
        fitted = ~held
        return _make_gate(seed, int(fitted.sum())).fit(
            features[fitted],
            labels[fitted],
            sample_weight=None if weights is None else weights[fitted],
            X_val=features[held],
            y_val=labels[held],
            sample_weight_val=None if weights is None else weights[held],
        )


def _log_proba(proba: np.ndarray) -> np.ndarray:
    """Log class probabilities, a zero probability held at the smallest float."""
    return np.log(np.maximum(proba, _TINY))


def _calibrated_proba(
    log_proba: np.ndarray, slope: float, offsets: np.ndarray
) -> np.ndarray:
    """Class probabilities proportional to ``exp(slope * log_proba + offsets)``."""
    logits = slope * log_proba + offsets
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class _GateLevels:
    """The predictor levels a cross-fitted gate's calibration offsets on their own.

    Indicator ``k`` marks rows whose feature column ``positions[k]`` equals
    ``values[k]``. Every other value of that column, the reference level and
    any level too thin for an offset of its own, takes no level offset, and so
    does a value the fit never saw. A one-hot categorical's level is its
    column at ``1``. ``references`` and ``thin`` name, as ``(position,
    value)`` pairs, each column's reference level and the levels too thin for
    offsets of their own, for the receipt.
    """

    positions: tuple[int, ...]
    values: tuple[float, ...]
    references: tuple[tuple[int, float], ...] = ()
    thin: tuple[tuple[int, float], ...] = ()

    def design(self, x: np.ndarray) -> np.ndarray:
        """The rows' level indicators, one column per offset level."""
        if not self.positions:
            return np.zeros((len(x), 0))
        return np.column_stack(
            [x[:, p] == v for p, v in zip(self.positions, self.values, strict=True)]
        ).astype(np.float64)


@dataclass(frozen=True)
class _GateLevelFit:
    """What a gate's level calibration came to (a :class:`GateLevelFit` name).

    ``levels`` holds the supported levels: offset under
    :attr:`GateLevelFit.OFFSETS`, tried and dropped under
    :attr:`GateLevelFit.BALANCE_NOT_MET`, none under
    :attr:`GateLevelFit.NO_SUPPORTED_LEVEL`. Its references and thin levels are
    recorded under every outcome.
    """

    status: str
    levels: _GateLevels


class _CrossFittedGate:
    """Fold gates mapped by one out-of-fold calibration, their probabilities averaged.

    Exposes the two members the draws read from a gate, ``classes_`` and
    ``predict_proba``, so every draw path takes it in place of the classifier.
    With ``levels`` the calibration's class offsets also move by the offsets of
    the levels each row sits in (``level_offsets``, one row per level, the
    first class's column zero). ``level_fit`` records what a level calibration
    came to, for a gate fitted with level columns.
    """

    def __init__(
        self,
        folds: Sequence[HistGradientBoostingClassifier],
        slope: float,
        offsets: np.ndarray,
        levels: _GateLevels | None = None,
        level_offsets: np.ndarray | None = None,
        level_fit: _GateLevelFit | None = None,
    ) -> None:
        self.folds = tuple(folds)
        self.slope = float(slope)
        self.offsets = np.asarray(offsets, dtype=np.float64)
        self.level_fit = level_fit
        has_levels = levels is not None and bool(levels.positions)
        self.levels = levels if has_levels else None
        self.level_offsets = (
            np.asarray(level_offsets, dtype=np.float64) if has_levels else None
        )
        if self.levels is not None and (
            self.level_offsets is None
            or self.level_offsets.shape
            != (len(self.levels.positions), len(self.offsets))
        ):
            raise ValueError(
                "A cross-fitted gate's level offsets must match its levels."
            )

    @property
    def classes_(self) -> np.ndarray:
        return self.folds[0].classes_

    def _row_offsets(self, x: np.ndarray) -> np.ndarray:
        if self.levels is None:
            return self.offsets
        return self.offsets[None, :] + self.levels.design(x) @ self.level_offsets

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        offsets = self._row_offsets(x)
        total = np.zeros((len(x), len(self.offsets)))
        for gate in self.folds:
            total += _calibrated_proba(
                _log_proba(gate.predict_proba(x)), self.slope, offsets
            )
        return total / len(self.folds)


def _stratified_folds(
    labels: np.ndarray,
    folds: int,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """A fold per row: each class's rows, in random order, dealt round the folds.

    With ``groups`` (integer codes, one per row) whole groups are dealt instead,
    so rows that share a group never sit on both sides of a fold. Each group is
    dealt with the rarest class it contains, counted in groups, so a rare class
    spreads across the folds as its rows would.
    """
    assignment = np.empty(len(labels), dtype=np.int64)
    if groups is None:
        for value in np.unique(labels):
            rows = rng.permutation(np.flatnonzero(labels == value))
            assignment[rows] = np.arange(len(rows)) % folds
        return assignment
    classes = np.unique(labels)
    present = np.zeros((int(groups.max()) + 1, len(classes)), dtype=bool)
    present[groups, np.searchsorted(classes, labels)] = True
    rarity = present.sum(axis=0)
    # Each group's stratum: the rarest of its classes (ties to the first).
    stratum = np.where(present, rarity[None, :], np.iinfo(np.int64).max).argmin(axis=1)
    group_fold = np.empty(len(present), dtype=np.int64)
    for index in range(len(classes)):
        members = rng.permutation(np.flatnonzero(stratum == index))
        group_fold[members] = np.arange(len(members)) % folds
    assignment[:] = group_fold[groups]
    return assignment


def _fit_gate_calibration(
    log_proba: np.ndarray, label_index: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray, str]:
    """Fit ``p_c ∝ exp(slope * log_proba_c + offset_c)`` by weighted likelihood.

    One slope shared by the classes and an offset per class (the first fixed
    at zero): Platt scaling of the gate's logit for two classes. At the
    optimum each offset's score equation makes the weighted mean of the
    calibrated probabilities equal its class's weighted rate. Newton steps,
    halved until the loss does not rise; the likelihood is concave, so they
    converge from the identity map.

    The balance is checked at exit (:data:`_GATE_BALANCE_TOLERANCE`). Where
    Newton's steps stall, as on saturated or constant scores, along which the
    slope and the offsets are not identified, damped (Levenberg-Marquardt)
    steps take over. If the balance still fails, or the slope is negative (an
    out-of-fold ranking worse than none), every row gets the class rates.

    Args:
        log_proba: Out-of-fold log class probabilities, one column per class.
        label_index: Each row's class, as a column index of ``log_proba``.
        weights: Per-row weights, with positive weight on every class.

    Returns:
        ``(slope, offsets, outcome)`` with ``offsets[0] == 0`` and ``outcome``
        :attr:`GateOutcome.CROSS_FITTED` or :attr:`GateOutcome.CLASS_RATES`.
    """
    n, k = log_proba.shape
    w = np.asarray(weights, dtype=np.float64) / float(np.mean(weights))
    onehot = np.zeros((n, k))
    onehot[np.arange(n), label_index] = 1.0
    rows = np.arange(n)
    rate = w @ onehot / w.sum()

    def unpack(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return float(theta[0]), np.concatenate([[0.0], theta[1:]])

    def loss(theta: np.ndarray) -> float:
        slope, offsets = unpack(theta)
        logits = slope * log_proba + offsets
        top = logits.max(axis=1)
        log_total = top + np.log(np.exp(logits - top[:, None]).sum(axis=1))
        return float(w @ (log_total - logits[rows, label_index]))

    def derivatives(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        slope, offsets = unpack(theta)
        proba = _calibrated_proba(log_proba, slope, offsets)
        residual = proba - onehot
        centred = log_proba - (proba * log_proba).sum(axis=1, keepdims=True)
        gradient = np.concatenate(
            [[w @ (residual * log_proba).sum(axis=1)], (w @ residual)[1:]]
        )
        hessian = np.empty((k, k))
        hessian[0, 0] = w @ (proba * centred**2).sum(axis=1)
        for c in range(1, k):
            hessian[0, c] = hessian[c, 0] = w @ (proba[:, c] * centred[:, c])
            for d in range(1, k):
                hessian[c, d] = w @ (proba[:, c] * (float(c == d) - proba[:, d]))
        return gradient, hessian

    def balanced(theta: np.ndarray) -> bool:
        slope, offsets = unpack(theta)
        proba = _calibrated_proba(log_proba, slope, offsets)
        gap = np.abs(w @ proba / w.sum() - rate)
        return bool(np.all(np.isfinite(gap)) and gap.max() <= _GATE_BALANCE_TOLERANCE)

    theta = np.zeros(k)
    theta[0] = 1.0
    current = loss(theta)
    for _ in range(100):
        gradient, hessian = derivatives(theta)
        step = np.linalg.solve(hessian + 1e-12 * np.eye(k), gradient)
        scale = 1.0
        trial_theta = theta - step
        trial = loss(trial_theta)
        while trial > current and scale > 1e-10:
            scale /= 2.0
            trial_theta = theta - scale * step
            trial = loss(trial_theta)
        if trial > current:
            break
        theta, previous, current = trial_theta, current, trial
        if previous - current <= 1e-13 * max(1.0, abs(current)):
            break
    if not balanced(theta):
        # Damped steps: a ridge that grows while a step would raise the loss
        # and shrinks after each accepted one, so a direction the scores do
        # not identify cannot stall the fit.
        damping = 1e-6
        for _ in range(500):
            gradient, hessian = derivatives(theta)
            scale = max(float(np.abs(np.diag(hessian)).max()), 1e-12)
            while damping <= 1e12:
                trial_theta = theta - np.linalg.solve(
                    hessian + damping * scale * np.eye(k), gradient
                )
                trial = loss(trial_theta)
                if np.isfinite(trial) and trial <= current:
                    break
                damping *= 10.0
            else:
                break
            theta, current = trial_theta, trial
            damping = max(damping / 10.0, 1e-12)
            if balanced(theta):
                break
    slope, offsets = unpack(theta)
    if slope < 0.0 or not balanced(theta):
        floor = np.maximum(rate, _TINY)
        return 0.0, np.log(floor) - np.log(floor[0]), GateOutcome.CLASS_RATES
    return slope, offsets, GateOutcome.CROSS_FITTED


def _select_gate_levels(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None,
    positions: Sequence[int | Sequence[int]],
) -> _GateLevels:
    """The levels of the declared feature columns that get offsets of their own.

    Each entry of ``positions`` is one feature column, whose levels are its
    distinct values, or a one-hot categorical's columns as a group, whose
    levels are its columns at ``1`` (a row marks at most one of them). In each
    column or group the level holding the most weight is the reference, so the
    offsets are identified without the ridge. Every other level gets an offset
    when it holds at least :data:`_GATE_LEVEL_MIN_ROWS` rows, with positive
    weight, of every sign class; a thinner level shares the reference's
    offsets. The references and the thin levels are kept for the receipt.
    """
    classes = np.unique(labels)
    w = (
        np.ones(len(labels))
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )

    def supported(member: np.ndarray) -> bool:
        return all(
            int((member & (labels == c)).sum()) >= _GATE_LEVEL_MIN_ROWS
            and float(w[member & (labels == c)].sum()) > 0.0
            for c in classes
        )

    chosen: list[tuple[int, float]] = []
    references: list[tuple[int, float]] = []
    thin: list[tuple[int, float]] = []
    for entry in positions:
        group = (
            (int(entry),)
            if isinstance(entry, (int, np.integer))
            else tuple(int(position) for position in entry)
        )
        if len(group) == 1:
            column = features[:, group[0]]
            values = np.unique(column)
            if len(values) < 2:
                continue
            candidates = [(group[0], float(value), column == value) for value in values]
        else:
            block = features[:, list(group)]
            if not np.isin(block, (0.0, 1.0)).all() or (block.sum(axis=1) > 1.0).any():
                raise ValueError(
                    "A one-hot level group must hold 0/1 columns that mark at most "
                    f"one level on each row; feature columns {list(group)} do not."
                )
            candidates = [
                (position, 1.0, block[:, k] == 1.0)
                for k, position in enumerate(group)
                if (block[:, k] == 1.0).any()
            ]
            if not candidates:
                continue
        masses = [float(w[member].sum()) for _, _, member in candidates]
        reference = int(np.argmax(masses))
        references.append(candidates[reference][:2])
        for k, (position, value, member) in enumerate(candidates):
            if k != reference:
                (chosen if supported(member) else thin).append((position, value))
    return _GateLevels(
        tuple(position for position, _ in chosen),
        tuple(value for _, value in chosen),
        references=tuple(references),
        thin=tuple(thin),
    )


def _fit_gate_level_calibration(
    log_proba: np.ndarray,
    label_index: np.ndarray,
    weights: np.ndarray,
    design: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, bool]:
    """Fit the gate calibration with an offset per class for each level as well.

    ``p_c ∝ exp(slope * log_proba_c + offset_c + Σ_k design_k * level_offset_kc)``
    by weighted likelihood, the first class's offsets fixed at zero and a
    small ridge (:data:`_GATE_LEVEL_RIDGE`) on the level offsets. At the
    optimum each level offset's score equation makes the weighted mean of the
    calibrated probabilities within its level equal its class's weighted rate
    there, to within the ridge, as the class offsets do over all rows
    (:func:`_fit_gate_calibration`): the calibration then holds the rate within
    every offset level, not only over the whole frame (microcosm#1276). Newton
    steps halved until the loss does not rise, then damped steps if the
    balance is not met, as there.

    Returns:
        ``(slope, offsets, level_offsets, ok)``: ``offsets`` with
        ``offsets[0] == 0``, ``level_offsets`` of shape ``(levels, classes)``
        with its first column zero, and ``ok`` false when the slope is negative
        or a class's balance, over all rows or within a level, is not met.
    """
    n, k = log_proba.shape
    m = design.shape[1]
    w = np.asarray(weights, dtype=np.float64) / float(np.mean(weights))
    onehot = np.zeros((n, k))
    rows = np.arange(n)
    onehot[rows, label_index] = 1.0
    size = 1 + (k - 1) * (1 + m)
    # One feature vector per row and class: the shared slope's log-probability,
    # then, for each class after the first, its offset and its level indicators.
    x = np.zeros((n, k, size))
    x[:, :, 0] = log_proba
    for c in range(1, k):
        x[:, c, c] = 1.0
        start = k + (c - 1) * m
        x[:, c, start : start + m] = design
    penalty = np.zeros(size)
    penalty[k:] = _GATE_LEVEL_RIDGE
    members = [design[:, j] > 0.0 for j in range(m)]

    def proba_of(theta: np.ndarray) -> np.ndarray:
        logits = np.einsum("ncd,d->nc", x, theta)
        logits -= logits.max(axis=1, keepdims=True)
        scaled = np.exp(logits)
        return scaled / scaled.sum(axis=1, keepdims=True)

    def loss(theta: np.ndarray) -> float:
        logits = np.einsum("ncd,d->nc", x, theta)
        top = logits.max(axis=1)
        log_total = top + np.log(np.exp(logits - top[:, None]).sum(axis=1))
        return float(
            w @ (log_total - logits[rows, label_index]) + 0.5 * penalty @ theta**2
        )

    def derivatives(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        proba = proba_of(theta)
        gradient = np.einsum("n,nc,ncd->d", w, proba - onehot, x) + penalty * theta
        mean = np.einsum("nc,ncd->nd", proba, x)
        hessian = -((mean * w[:, None]).T @ mean)
        for c in range(k):
            xc = x[:, c, :]
            hessian += (xc * (w * proba[:, c])[:, None]).T @ xc
        return gradient, hessian + np.diag(penalty)

    def balanced(theta: np.ndarray) -> bool:
        proba = proba_of(theta)
        gaps = [np.abs(w @ (proba - onehot) / w.sum())]
        for member in members:
            wm = w[member]
            gaps.append(np.abs(wm @ (proba[member] - onehot[member]) / wm.sum()))
        gap = np.concatenate(gaps)
        return bool(
            np.all(np.isfinite(gap)) and gap.max() <= _GATE_LEVEL_BALANCE_TOLERANCE
        )

    theta = np.zeros(size)
    theta[0] = 1.0
    current = loss(theta)
    for _ in range(100):
        gradient, hessian = derivatives(theta)
        step = np.linalg.solve(hessian + 1e-12 * np.eye(size), gradient)
        scale = 1.0
        trial_theta = theta - step
        trial = loss(trial_theta)
        while trial > current and scale > 1e-10:
            scale /= 2.0
            trial_theta = theta - scale * step
            trial = loss(trial_theta)
        if trial > current:
            break
        theta, previous, current = trial_theta, current, trial
        if previous - current <= 1e-13 * max(1.0, abs(current)):
            break
    if not balanced(theta):
        damping = 1e-6
        for _ in range(500):
            gradient, hessian = derivatives(theta)
            scale = max(float(np.abs(np.diag(hessian)).max()), 1e-12)
            while damping <= 1e12:
                trial_theta = theta - np.linalg.solve(
                    hessian + damping * scale * np.eye(size), gradient
                )
                trial = loss(trial_theta)
                if np.isfinite(trial) and trial <= current:
                    break
                damping *= 10.0
            else:
                break
            theta, current = trial_theta, trial
            damping = max(damping / 10.0, 1e-12)
            if balanced(theta):
                break
    slope = float(theta[0])
    offsets = np.concatenate([[0.0], theta[1:k]])
    level_offsets = np.zeros((m, k))
    for c in range(1, k):
        start = k + (c - 1) * m
        level_offsets[:, c] = theta[start : start + m]
    return slope, offsets, level_offsets, bool(slope >= 0.0 and balanced(theta))


def _can_cross_fit(labels: np.ndarray, groups: np.ndarray | None = None) -> bool:
    """Whether every class can have a row in every fold of a cross-fitted gate.

    A class needs at least one row (one group, with ``groups``) per fold.
    """
    if groups is None:
        counts = np.unique(labels, return_counts=True)[1]
    else:
        pairs = np.unique(np.column_stack([labels, groups]), axis=0)
        counts = np.unique(pairs[:, 0], return_counts=True)[1]
    return int(counts.min()) >= _GATE_CROSS_FIT_FOLDS


def _folds_carry_every_class(
    folds: np.ndarray, labels: np.ndarray, weights: np.ndarray | None
) -> bool:
    """Whether every fold's training rows carry weight for every class."""
    classes = np.unique(labels)
    for fold in range(_GATE_CROSS_FIT_FOLDS):
        training = folds != fold
        for value in classes:
            members = training & (labels == value)
            carried = members.sum() if weights is None else weights[members].sum()
            if not carried > 0:
                return False
    return True


def _class_balanced_weights(
    labels: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """Row weights rescaled so every class carries the same total weight.

    A row keeps its weight relative to the rows of its own class. The result
    averages one, so the classifier's fit is on the scale of an unweighted one.

    :func:`_cross_fit_gate` calls this only once every fold's training rows
    carry weight for every class (:func:`_folds_carry_every_class`, the same
    test on the same totals); otherwise the whole gate falls back to the
    in-sample gate (:attr:`GateOutcome.WEIGHTLESS_FOLD`), so no fit meets the
    refusal below. A class whose total overflows to infinity does carry
    weight, and a fit can reach that. Its rows weigh zero here, as before;
    if every class's total overflows, the rescale divides by a zero sum and
    every row's weight is NaN, as before.

    Raises:
        ValueError: If a class's rows carry no weight (a total that is not
            positive), naming the class: dividing by that total would give its
            rows NaN weights.
    """
    base = (
        np.ones(len(labels), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    balanced = np.empty(len(labels), dtype=np.float64)
    for value in np.unique(labels):
        members = labels == value
        total = base[members].sum()
        if not total > 0.0:
            raise ValueError(
                "Class-balanced weights need every class to carry positive "
                f"total weight; class {value!s} carries {float(total)!r} in "
                "these rows."
            )
        balanced[members] = base[members] / total
    return balanced * (len(labels) / balanced.sum())


def _cross_fit_gate(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None,
    seed: int,
    groups: np.ndarray | None = None,
    *,
    balanced: bool = False,
    level_positions: Sequence[int | Sequence[int]] = (),
) -> tuple[_CrossFittedGate | None, str]:
    """Fit a gate per fold and calibrate them on their out-of-fold probabilities.

    Each of :data:`_GATE_CROSS_FIT_FOLDS` folds (stratified by class, and dealt
    by whole group with ``groups``) is scored by a gate fitted the same way on
    the other folds, and the calibration fitted on those scores maps every fold
    gate. The fold assignment and the fold gates' seeds derive from ``seed``,
    the one the in-sample gate would take, so nothing else in the fit's RNG
    stream moves. Every class must have a row in every fold
    (:func:`_can_cross_fit`). With ``balanced`` each fold gate is fitted on
    its training rows' class-balanced weights (:func:`_class_balanced_weights`);
    the calibration always takes the rows' own weights. With
    ``level_positions`` (feature columns, or a one-hot categorical's columns
    as a group) the calibration also gives each supported level of those
    columns offsets of its own (:func:`_select_gate_levels`,
    :func:`_fit_gate_level_calibration`); where no level is supported, or that
    fit's balance fails, the calibration is the one without levels. Either
    way the gate records what the level fit came to (``level_fit``).

    Returns:
        ``(gate, outcome)``. ``gate`` is ``None``, with outcome
        :attr:`GateOutcome.WEIGHTLESS_FOLD`, when some fold's training rows
        carry no weight for a class, which no row count rules out once rows
        can weigh zero; the caller then fits the in-sample gate.
    """
    classes = np.unique(labels)
    fold_stream, gate_stream = np.random.SeedSequence(seed).spawn(2)
    folds = _stratified_folds(
        labels, _GATE_CROSS_FIT_FOLDS, np.random.default_rng(fold_stream), groups
    )
    if not _folds_carry_every_class(folds, labels, weights):
        return None, GateOutcome.WEIGHTLESS_FOLD
    gate_seeds = np.random.default_rng(gate_stream).integers(
        0, 2**31 - 1, size=_GATE_CROSS_FIT_FOLDS
    )
    log_proba = np.empty((len(labels), len(classes)))
    gates = []
    for fold in range(_GATE_CROSS_FIT_FOLDS):
        held = folds == fold
        fold_weights = None if weights is None else weights[~held]
        if balanced:
            fold_weights = _class_balanced_weights(labels[~held], fold_weights)
        gate = _fit_gate_classifier(
            int(gate_seeds[fold]),
            features[~held],
            labels[~held],
            fold_weights,
            None if groups is None else groups[~held],
        )
        if not np.array_equal(np.asarray(gate.classes_), classes):
            raise ValueError(
                "A cross-fitted fold gate lost a sign class although every "
                "class has a row in every fold; refusing an inconsistent gate."
            )
        log_proba[held] = _log_proba(gate.predict_proba(features[held]))
        gates.append(gate)
    label_index = np.searchsorted(classes, labels)
    calibration_weights = np.ones(len(labels)) if weights is None else weights
    level_fit: _GateLevelFit | None = None
    if level_positions:
        levels = _select_gate_levels(features, labels, weights, level_positions)
        if levels.positions:
            slope, offsets, level_offsets, ok = _fit_gate_level_calibration(
                log_proba, label_index, calibration_weights, levels.design(features)
            )
            if ok:
                fitted = _GateLevelFit(GateLevelFit.OFFSETS, levels)
                return (
                    _CrossFittedGate(
                        gates, slope, offsets, levels, level_offsets, level_fit=fitted
                    ),
                    GateOutcome.CROSS_FITTED,
                )
            level_fit = _GateLevelFit(GateLevelFit.BALANCE_NOT_MET, levels)
        else:
            level_fit = _GateLevelFit(GateLevelFit.NO_SUPPORTED_LEVEL, levels)
    slope, offsets, outcome = _fit_gate_calibration(
        log_proba, label_index, calibration_weights
    )
    return _CrossFittedGate(gates, slope, offsets, level_fit=level_fit), outcome


def _interp_rows(
    quantiles: np.ndarray, grid: np.ndarray, predictions: np.ndarray
) -> np.ndarray:
    """Per-row linear interpolation of grid predictions at per-row quantiles.

    Equivalent to ``[np.interp(q[i], grid, predictions[i]) for i]`` but
    vectorized: ``grid`` (the quantile knots) is shared across rows, so one
    ``searchsorted`` locates every row's bracket at once and the interpolation
    is a single weighted blend. Quantiles outside ``grid`` clamp to the end
    values (the ``np.interp`` convention), so ``q`` at/near 0 or 1 reads the
    observed conditional min/max.

    Args:
        quantiles: One quantile per row, shape ``(m,)``.
        grid: Ascending quantile knots the forest was queried at, shape
            ``(g,)``.
        predictions: Predicted values, shape ``(m, g)``, row-aligned with
            ``quantiles`` and column-aligned with ``grid``.

    Returns:
        One interpolated value per row, shape ``(m,)``.
    """
    upper = np.searchsorted(grid, quantiles, side="left")
    upper = np.clip(upper, 1, len(grid) - 1)
    lower = upper - 1
    grid_lo = grid[lower]
    grid_hi = grid[upper]
    span = grid_hi - grid_lo
    weight = np.where(span > 0, (quantiles - grid_lo) / span, 0.0)
    weight = np.clip(weight, 0.0, 1.0)  # clamp q outside the grid to the ends
    rows = np.arange(len(quantiles))
    values_lo = predictions[rows, lower]
    values_hi = predictions[rows, upper]
    return values_lo + weight * (values_hi - values_lo)


def _locate_rows(
    values: np.ndarray,
    placement: np.ndarray,
    grid: np.ndarray,
    predictions: np.ndarray,
) -> np.ndarray:
    """Per-row inverse of :func:`_interp_rows`: the quantile each value sits at.

    ``_interp_rows`` reads a row's draw off the piecewise-linear curve through
    its grid predictions; this locates a value on that same curve and returns
    the quantile there. A value strictly between two knots is located by the
    inverse of the linear blend, so ``_interp_rows`` at the result gives the
    value back exactly. Where the curve is flat the conditional holds an atom:
    every quantile across the stretch draws the same value, so the position is
    placed inside the stretch by ``placement`` (one uniform per row) and a
    value equal to an atom spreads uniformly over the atom's probability mass.
    A value below the first knot is placed in ``[0, grid[0])`` and one above
    the last knot in ``[grid[-1], 1)``, again by ``placement``; the result
    always lies in ``[0, 1)``.

    Args:
        values: One observed value per row, shape ``(m,)``.
        placement: One uniform in ``[0, 1)`` per row, shape ``(m,)``.
        grid: Ascending quantile knots the forest was queried at, shape
            ``(g,)``.
        predictions: Predicted values, shape ``(m, g)``, non-decreasing along
            each row (quantiles of one conditional), row-aligned with
            ``values`` and column-aligned with ``grid``.

    Returns:
        One quantile per row, shape ``(m,)``.

    Raises:
        ValueError: If a prediction row decreases along the grid, which no
            quantile curve does; locating a value on it would be ambiguous.
    """
    values = np.asarray(values, dtype=np.float64)
    placement = np.asarray(placement, dtype=np.float64)
    m, g = predictions.shape
    if (np.diff(predictions, axis=1) < 0.0).any():
        raise ValueError("grid predictions must be non-decreasing along each row.")
    out = np.empty(m, dtype=np.float64)
    if m == 0:
        return out
    below = (predictions < values[:, None]).sum(axis=1)
    at_or_below = (predictions <= values[:, None]).sum(axis=1)
    # Knots equal to the value form a flat stretch from ``below`` to
    # ``at_or_below - 1``; place the row inside it.
    flat = at_or_below > below
    if flat.any():
        low = np.clip(below[flat], 0, g - 1)
        high = np.clip(at_or_below[flat] - 1, 0, g - 1)
        out[flat] = grid[low] + placement[flat] * (grid[high] - grid[low])
    strict = ~flat
    interior = strict & (below > 0) & (below < g)
    if interior.any():
        rows = np.flatnonzero(interior)
        upper = below[interior]
        lower_knot = predictions[rows, upper - 1]
        upper_knot = predictions[rows, upper]
        weight = (values[interior] - lower_knot) / (upper_knot - lower_knot)
        out[interior] = grid[upper - 1] + weight * (grid[upper] - grid[upper - 1])
    under = strict & (below == 0)
    if under.any():
        out[under] = placement[under] * grid[0]
    over = strict & (below == g)
    if over.any():
        out[over] = grid[-1] + placement[over] * (1.0 - grid[-1])
    return np.clip(out, 0.0, np.nextafter(1.0, 0.0))


_SERIALIZED_FOREST_N_JOBS = 1


@dataclass(frozen=True)
class _Forest:
    """A fitted quantile forest plus the feature columns it was fit on."""

    model: RandomForestQuantileRegressor
    columns: tuple[str, ...]

    def __getstate__(self) -> dict[str, object]:
        """Return a worker-count-neutral pickle payload.

        ``RandomForestQuantileRegressor.n_jobs`` controls only runtime
        parallelism. A shallow model copy lets serialization pin that field
        without mutating the fitted object that will perform the first draw.
        """

        model = copy.copy(self.model)
        model.n_jobs = _SERIALIZED_FOREST_N_JOBS
        return {"model": model, "columns": self.columns}

    def __setstate__(self, state: Mapping[str, object]) -> None:
        """Restore the current runtime worker setting after trusted loading."""

        model = state["model"]
        if not isinstance(model, RandomForestQuantileRegressor):
            raise TypeError("Serialized QRF forest model has an invalid type.")
        columns = state["columns"]
        if not isinstance(columns, tuple) or any(
            not isinstance(column, str) for column in columns
        ):
            raise TypeError("Serialized QRF forest columns are invalid.")
        model.n_jobs = _fit_n_jobs()
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "columns", columns)

    def draw(self, frame: pd.DataFrame, quantiles: np.ndarray) -> np.ndarray:
        """Draw one value per row at that row's quantile.

        The forest is queried on a shared fine grid of quantiles, then each
        row's value is read out by **linearly interpolating** its predicted
        grid values at its exact quantile — not by snapping to the nearest grid
        point. Snapping quantizes every draw to one of the grid's quantiles,
        which flattens the conditional and biases tail draws toward the
        grid-bracket interior; interpolation reads the true per-row quantile.

        The grid includes points adjacent to 0 and 1 (see :data:`_QUANTILE_GRID`),
        so the observed conditional min and max are drawable: ``q=1`` is the
        observed maximum, not extrapolation, and a draw with quantile near 1
        must be able to reach it.

        The predict is chunked over rows (:data:`_PREDICT_CHUNK_ROWS`) so the
        ``(n_rows x n_grid)`` prediction matrix never has to materialize whole —
        at 3M+ rows that matrix alone would be tens of GB — and the chunks run
        **in parallel** across a thread pool (:func:`_predict_workers`).
        ``quantile_forest``'s Cython ``predict`` releases the GIL over its
        per-sample aggregation, so the threads run that aggregation — the serial
        bottleneck when ``max_samples_leaf`` keeps full leaf populations — truly
        concurrently, without serializing the fitted forest to any worker.

        The forest is queried with the rows sorted by their first fitted columns
        (:meth:`_grid_predictions`), so rows that share those values, which tend
        to reach the same leaves, are queried one after another; each value is
        written back to its row's position.

        The parallel draw is **bit-identical** to a serial one: each row's value
        depends only on that row (the forest predict is pure per row), so
        neither the chunk boundaries nor the order the rows are queried in ever
        change a result. The tests pin this exact equality rather than an
        approximate match.

        Args:
            frame: Feature rows (must carry the fitted columns).
            quantiles: One quantile in ``[0, 1]`` per row.

        Returns:
            One drawn value per row, positionally aligned with ``frame``.
        """
        features = frame.loc[:, list(self.columns)].to_numpy(dtype=np.float64)
        quantiles = np.asarray(quantiles, dtype=np.float64)
        n = len(features)
        out = np.empty(n, dtype=np.float64)
        if n == 0:
            return out

        def _read(positions: np.ndarray, predictions: np.ndarray) -> None:
            # Disjoint row positions: each row is written by exactly one worker,
            # so the shared ``out`` needs no lock.
            out[positions] = _interp_rows(
                quantiles[positions], _QUANTILE_GRID, predictions
            )

        self._grid_predictions(features, _read)
        return out

    def quantile_positions(
        self,
        frame: pd.DataFrame,
        values: np.ndarray,
        placement: np.ndarray,
    ) -> np.ndarray:
        """The quantile at which each row's value sits on its conditional.

        The inverse of :meth:`draw`: the forest is queried on the same grid,
        and each row's value is located on the piecewise-linear curve
        :meth:`draw` reads (:func:`_locate_rows`). ``placement`` gives one
        uniform per row that places the value inside a flat stretch of the
        curve (a conditional atom) or beyond its ends, so a value shared by
        many leaf samples covers the atom's probability mass uniformly rather
        than collapsing onto one quantile. :meth:`draw` at the returned
        quantile reproduces the value exactly where the curve is strictly
        increasing, and the atom's value across a flat stretch.

        Args:
            frame: Feature rows (must carry the fitted columns).
            values: One observed value per row, positionally aligned.
            placement: One uniform in ``[0, 1)`` per row, positionally aligned.

        Returns:
            One quantile in ``[0, 1)`` per row, positionally aligned with
            ``frame``.
        """
        features = frame.loc[:, list(self.columns)].to_numpy(dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        placement = np.asarray(placement, dtype=np.float64)
        n = len(features)
        if values.shape != (n,) or placement.shape != (n,):
            raise ValueError("values and placement must have one entry per row.")
        out = np.empty(n, dtype=np.float64)
        if n == 0:
            return out

        def _locate(positions: np.ndarray, predictions: np.ndarray) -> None:
            out[positions] = _locate_rows(
                values[positions], placement[positions], _QUANTILE_GRID, predictions
            )

        self._grid_predictions(features, _locate)
        return out

    def _only_training_value(self) -> float | None:
        """The value every training target holds, or ``None`` if they differ."""
        values = np.asarray(self.model.forest_.y_train, dtype=np.float64)
        lowest = values.min()
        return float(lowest) if lowest == values.max() else None

    def _grid_predictions(
        self,
        features: np.ndarray,
        consume: Callable[[np.ndarray, np.ndarray], None],
    ) -> None:
        """Predict the quantile grid per row in bounded, parallel chunks.

        The rows are queried in lexicographic order of their first
        :data:`_SORT_KEY_COLUMNS` fitted columns: the first column is the first
        sort key, the next ones break ties, and rows equal in all of them keep
        their given order. Rows that share these values tend to reach the same
        leaves, so the forest reads those leaves' stored values for one row
        after another, while they are still in the CPU's cache. Each chunk is
        gathered from ``features`` by
        position, so no sorted copy of the whole table is made. Rows that are
        not a two-dimensional table with at least one column are not sorted, so
        the library refuses them with its own message.

        ``consume(positions, predictions)`` receives each chunk's rows'
        positions in ``features`` and its ``len(positions) x len(grid)``
        prediction matrix, one row per position. The chunks' positions are
        disjoint, so a consumer writing its own rows of an output needs no
        lock. A row's predictions are the same whichever rows share its chunk
        (the forest predict is pure per row), so neither the sort nor the chunk
        boundaries change a value, and the parallel pass is bit-identical to a
        serial one in the caller's order; the tests pin that exact equality.

        A forest whose training targets all hold one value is not queried: the
        grid is filled with that value, which is what the library predicts for
        every row and quantile. Such a forest is common, because a yes/no
        target's positive forest is fit on rows that are all ``1``, and querying
        it is slow. Its trees have nothing to split on, so each is one leaf of
        every training row, and the library would read all of them, once per
        tree, for every row it predicts.
        """
        grid = _QUANTILE_GRID
        n = len(features)
        if n == 0:
            return
        workers = _predict_workers()
        # Bound the (rows x grid) matrix per chunk (memory) while cutting enough
        # chunks to balance across workers. Boundaries are draw-invariant, so
        # this only changes *when* each row is computed, never *what* it is.
        chunk = max(1, min(_PREDICT_CHUNK_ROWS, -(-n // (4 * workers))))
        bounds = [(start, min(start + chunk, n)) for start in range(0, n, chunk)]

        only_value = self._only_training_value()
        # ``np.lexsort`` sorts by its last key first, so the key columns are
        # passed in reverse order; it is stable, so rows equal in every key
        # keep their order. A forest that is never queried needs no sort, and
        # rows that are not a table with columns are left for the library to
        # refuse.
        sortable = only_value is None and features.ndim == 2 and features.shape[1] > 0
        order = (
            np.lexsort(features[:, :_SORT_KEY_COLUMNS].T[::-1])
            if sortable
            else np.arange(n)
        )

        def _predict_chunk(bound: tuple[int, int]) -> None:
            start, stop = bound
            positions = order[start:stop]
            rows = features[positions]
            if only_value is None:
                # quantile-forest 1.5 defaults to "averaged_inverted_cdf"; the
                # draws read each quantile by linear interpolation between the
                # weighted leaf values, as they did under 1.4 (microcosm#1691).
                predictions = np.asarray(
                    self.model.predict(
                        rows, quantiles=list(grid), interpolation="linear"
                    )
                ).reshape(stop - start, len(grid))
            else:
                # ``apply`` makes the checks on its input that ``predict`` makes.
                self.model.apply(rows)
                predictions = np.full((stop - start, len(grid)), only_value)
            consume(positions, predictions)

        # The threads that run the chunks, this method's or the library's own,
        # change the process's warning filters (_fit_forest).
        with warnings.catch_warnings():
            if workers <= 1 or len(bounds) <= 1:
                for bound in bounds:
                    _predict_chunk(bound)
                return

            # Force the forest's own ``apply`` to run serially inside each worker:
            # the outer pool already saturates the cores, so leaving it at the fit's
            # ``n_jobs=-1`` would fan a thread pool under every worker and thrash.
            # This synchronous pass owns the model, so the swap-and-restore is safe.
            saved_n_jobs = self.model.n_jobs
            self.model.n_jobs = 1
            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for _ in pool.map(_predict_chunk, bounds):
                        pass
            finally:
                self.model.n_jobs = saved_n_jobs


#: Fine symmetric quantile grid used to read per-row draws. The interior is an
#: evenly spaced grid over ``(0, 1)``; points adjacent to 0 and 1 are prepended
#: and appended so the *observed* conditional extremes are drawable. The maximum
#: is the ``q=1`` order statistic (and the minimum the ``q=0`` one), which a
#: forest can return exactly — it is reading an observed value, not
#: extrapolating past it — so excluding the endpoints (as the nearest-snap grid
#: did) needlessly truncates the tails. ``np.interp`` then maps any per-row
#: quantile, including ones at or beyond the grid ends, onto these values.
_GRID_EPS = 1e-6
_QUANTILE_GRID = np.concatenate(
    [
        [_GRID_EPS],
        np.linspace(1.0 / 202.0, 1.0 - 1.0 / 202.0, 201),
        [1.0 - _GRID_EPS],
    ]
)

#: Row-batch size for the draw predict. Bounds the ``(rows x grid)`` matrix and
#: the quantile-forest workspace so large support frames stream in fixed-memory
#: blocks instead of allocating the whole draw at once. Also the per-chunk cap
#: for the parallel draw, so a chunk's prediction matrix stays bounded no matter
#: how few workers split how many rows.
_PREDICT_CHUNK_ROWS = 10_000

#: How many leading fitted columns the grid prediction sorts its query rows by,
#: for a draw and for ``quantile_positions`` alike. The sort runs on one thread
#: before the prediction threads start, and ``np.lexsort`` runs one stable sort
#: of the rows per key column, so each further key column adds elapsed time that
#: the prediction threads cannot share. At the US base build's size (421,119
#: rows, 32 trees), a key of every column made a draw with 55 columns take
#: longer in elapsed time than no sort, while the first 4 columns made it faster
#: with 7, 30 and 55 columns (microcosm#2453).
_SORT_KEY_COLUMNS = 4

#: Environment override for the parallel draw's worker count. A build tool sets
#: it to leave cores for concurrent work or to pin timing; unset defaults to
#: :func:`default_predict_workers`.
_PREDICT_WORKERS_ENV = "POPULACE_FIT_PREDICT_WORKERS"

#: Environment override for quantile-forest fit parallelism. Unset retains the
#: historical ``n_jobs=-1`` behavior, which joblib resolves to
#: :func:`joblib.cpu_count` threads; checkpointed production builds can pin it
#: to one (or another positive width) without changing the model API.
_N_JOBS_ENV = "POPULACE_FIT_N_JOBS"

#: A target whose ``y`` has at most this many distinct values is treated as
#: near-discrete for leaf-storage purposes. Continuous dollar targets have
#: distinct counts in the thousands; the pathological class (QBI
#: ``*_would_be_qualified`` six-level ratios, ``business_is_sstb``, mortgage
#: origination years) tops out at 17.
_DISCRETE_Y_UNIQUE_MAX = 32

#: Per-leaf sample cap applied to near-discrete targets in place of full leaf
#: retention. A leaf's conditional over at most a few dozen atoms is estimated
#: from this many seeded samples with multinomial error ~1/sqrt(4096) per atom
#: share — invisible at draw time. The cap was set when quantile-forest padded
#: every leaf's list of training rows to the longest one, a store that with
#: full retention reached 57-67GB on a single such target (Build M base,
#: target 40). quantile-forest 1.5 stores only the rows each leaf holds; the
#: cap still bounds how many rows a prediction reads from such a leaf.
_DISCRETE_Y_LEAF_BOUND = 4_096


def _fit_n_jobs() -> int:
    """Resolve quantile-forest fit parallelism.

    Unset preserves the historical ``n_jobs=-1`` default. joblib resolves a
    negative ``n_jobs`` when it starts the fit's and ``apply``'s threads, as
    ``joblib.cpu_count() + 1 + n_jobs``, so ``-1`` already counts only the
    CPUs the process may use (see :func:`default_predict_workers`). Chain
    states and the ``audit_thread_controls`` of the primary-QRF worker binding
    record the literal ``-1``, not that count, and no resume compares either
    record: the count changes no draw. If the environment variable is present
    it must be a strict positive base-10 integer; in particular, an empty
    string is an invalid configured value rather than a second spelling of
    "unset".

    Raises:
        ValueError: If ``POPULACE_FIT_N_JOBS`` is set to anything other than a
            positive integer.
    """
    override = os.environ.get(_N_JOBS_ENV)
    if override is None:
        return -1
    try:
        jobs = int(override)
    except ValueError:
        raise ValueError(
            f"{_N_JOBS_ENV} must be a positive integer, got {override!r}."
        ) from None
    if jobs < 1 or str(jobs) != override:
        raise ValueError(f"{_N_JOBS_ENV} must be a positive integer, got {override!r}.")
    return jobs


def default_predict_workers() -> int:
    """The draw's thread-pool width when ``POPULACE_FIT_PREDICT_WORKERS`` is unset.

    :func:`joblib.cpu_count` is the smallest of the machine's logical CPU
    count, the process's CPU affinity mask, a Linux cgroup CPU quota (cgroup
    v2 ``cpu.max`` or v1 ``cpu.cfs_quota_us``, rounded up) and
    ``LOKY_MAX_CPU_COUNT``, and at least 1. It is 1 when joblib has turned
    multiprocessing off (``JOBLIB_MULTIPROCESSING=0``, or no working
    semaphores), as tree building with ``n_jobs=-1`` then also runs on one
    thread. :func:`os.cpu_count`, the default before it, counts only the
    machine's CPUs: in a container held to a CPU quota it started one thread
    per host CPU, and the quota then paused them. The value can change within
    a process (when ``LOKY_MAX_CPU_COUNT`` or the affinity mask changes), so
    callers read it when they need it.

    The primary-QRF worker identity records this value for an unset override
    (``microcosm.build.us_runtime.worker_identity``), so both read it here.

    Raises:
        ValueError: If ``LOKY_MAX_CPU_COUNT`` is not an integer, which joblib
            refuses, or joblib cannot parse the cgroup CPU quota.
    """
    try:
        return joblib.cpu_count()
    except ValueError as error:
        raise ValueError(
            "Cannot size the QRF draw's thread pool: joblib.cpu_count() failed "
            f"with LOKY_MAX_CPU_COUNT={os.environ.get('LOKY_MAX_CPU_COUNT')!r} "
            f"({error}). LOKY_MAX_CPU_COUNT must be unset or an integer, and "
            "the process's cgroup CPU quota must be readable."
        ) from error


def _predict_workers() -> int:
    """Resolve the draw's thread-pool width.

    Threads, not processes: ``quantile_forest``'s Cython ``predict`` runs its
    per-sample aggregation under ``with nogil`` (a serial loop, no internal
    ``prange``), so it releases the GIL and a *shared* fitted forest is queried
    concurrently across row chunks with no per-worker serialization. A process
    pool would instead pickle the whole forest into every worker — hundreds of
    MB to gigabytes each, re-paid on every fit in the fit-then-predict-per-
    pattern transfer path — for no speed gain over the GIL-free threads.

    Defaults to :func:`default_predict_workers`; ``POPULACE_FIT_PREDICT_WORKERS``
    overrides it with a positive integer.

    Raises:
        ValueError: If the override is set but not a positive integer, or
            :func:`default_predict_workers` fails with the override unset.
    """
    override = os.environ.get(_PREDICT_WORKERS_ENV)
    if override is None or not override.strip():
        return default_predict_workers()
    try:
        workers = int(override)
    except ValueError:
        raise ValueError(
            f"{_PREDICT_WORKERS_ENV} must be a positive integer, got {override!r}."
        ) from None
    if workers < 1:
        raise ValueError(
            f"{_PREDICT_WORKERS_ENV} must be a positive integer, got {workers}."
        )
    return workers


def _refuse_missing_predictors(x: np.ndarray, columns: tuple[str, ...]) -> None:
    """Raise if a row the forest is grown on has a missing predictor value.

    quantile-forest 1.4.2 refused a NaN predictor when fitting; 1.5 fits with
    it, sending missing values down one side of each split. The QRF has no rule
    for missing predictors (callers fit on complete donor rows), so this keeps
    1.4.2's refusal, on the same rows: those the weighted resample drew. The
    library still refuses infinite values itself.

    Raises:
        ValueError: Naming the first predictor column with a missing value and
            how many resampled rows hold one; a donor row drawn twice counts
            twice.
    """
    missing_per_column = np.isnan(x).sum(axis=0)
    if missing_per_column.any():
        first = int(np.flatnonzero(missing_per_column)[0])
        raise ValueError(
            f"QRF predictor {columns[first]!r} has "
            f"{int(missing_per_column[first])} missing (NaN) values among the "
            "resampled rows the forest is grown on (a donor row counts once per "
            "draw); fit on complete donor rows."
        )


def _fit_forest(
    x: np.ndarray,
    y: np.ndarray,
    columns: tuple[str, ...],
    weights: np.ndarray | None,
    *,
    seed: int,
    n_estimators: int,
    max_samples_leaf: int | float | None,
    rng: np.random.Generator,
) -> _Forest:
    """Weighted-bootstrap the rows, then grow a quantile forest on them.

    ``max_samples_leaf`` is passed through to the forest: the quantile-forest
    default of ``1`` keeps only one sample per leaf, which thins each row's
    conditional to ~``n_estimators`` atoms and undershoots tail mass; ``None``
    keeps every leaf sample, so the conditional reflects the full leaf
    population.

    Near-discrete targets are the exception to the ``None`` policy: nodes whose
    ``y`` is already pure stop splitting, so a dominant repeated value
    concentrates into leaves holding hundreds of thousands of identical
    samples. Such a leaf's conditional is a distribution over a handful of
    atoms, so a seeded subsample of :data:`_DISCRETE_Y_LEAF_BOUND` values per
    leaf reproduces every leaf quantile to multinomial noise while bounding
    the rows each prediction reads from it (and, under quantile-forest 1.4's
    padded leaf store, the store's size; see the constant); the guard
    triggers on the pre-bootstrap ``y`` so it is a deterministic property of
    the donor column, and it never touches continuous targets or explicit
    ``max_samples_leaf`` configurations.
    """
    x_fit, y_fit = _weighted_bootstrap(x, y, weights, rng)
    _refuse_missing_predictors(x_fit, columns)
    effective_max_samples_leaf = max_samples_leaf
    if max_samples_leaf is None and 2 <= len(np.unique(y)) <= _DISCRETE_Y_UNIQUE_MAX:
        effective_max_samples_leaf = _DISCRETE_Y_LEAF_BOUND
        print(
            "microcosm-fit: near-discrete target "
            f"({len(np.unique(y))} distinct values); bounding "
            f"max_samples_leaf at {_DISCRETE_Y_LEAF_BOUND} for this forest.",
            flush=True,
        )
    model = RandomForestQuantileRegressor(
        n_estimators=n_estimators,
        max_samples_leaf=effective_max_samples_leaf,
        random_state=seed,
        # Tree fitting and prediction parallelize without affecting the
        # seed-determined draws; forests are deterministic per random_state
        # regardless of worker count.
        n_jobs=_fit_n_jobs(),
    )
    # Each thread the library starts saves, empties and restores the one list of
    # warning filters the process has, and overlapping threads can restore it
    # wrongly. Leaving this block after a fit that finished puts the caller's own
    # list back. When one thread raises, the others can still be running as the
    # block ends, and can change the list after it.
    with warnings.catch_warnings():
        model.fit(x_fit, y_fit)
    return _Forest(model=model, columns=columns)


#: Sentinel marking a target whose fitted forests were freed by
#: ``predict(release_models=True)``.
_RELEASED = object()


@dataclass(frozen=True)
class _TargetModel:
    """The fitted pipeline for one numeric target: its regime, gate, forests.

    Attributes:
        regime: The detected :class:`Regime` label.
        columns: The predictor columns this target was fit on (predictors plus
            the targets chained before it).
        gate: The sign-gate classifier (cross-fitted when the model's
            :class:`GateCalibration` asks for it), or ``None`` for ungated
            regimes.
        positive: The positive-magnitude forest, or ``None``.
        negative: The negative-magnitude forest, or ``None``.
        gate_outcome: The calibration the gate actually has
            (:class:`GateOutcome`), or ``None`` for ungated regimes.
    """

    regime: str
    columns: tuple[str, ...]
    gate: HistGradientBoostingClassifier | _CrossFittedGate | None
    positive: _Forest | None
    negative: _Forest | None
    gate_outcome: str | None = None


_CHAIN_STATE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class _IndexIdentity:
    """Compact, JSON-safe identity for a pandas row index.

    Checkpoint state must not embed millions of index values, but resuming on a
    reordered recipient would corrupt every chained prior. A SHA-256 digest of
    pandas' stable per-value hashes, combined with the exact index class, dtype,
    names, and length, gives the state a fixed-size row-order identity.
    """

    length: int
    class_name: str
    dtype: str
    names_repr: str
    sha256: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "length": self.length,
            "class_name": self.class_name,
            "dtype": self.dtype,
            "names_repr": self.names_repr,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> _IndexIdentity:
        """Restore an identity from :meth:`to_dict` output."""
        expected = {"length", "class_name", "dtype", "names_repr", "sha256"}
        if set(value) != expected:
            raise ValueError(
                "QRF chain index identity keys must be exactly "
                f"{sorted(expected)}, got {sorted(value)}."
            )
        length = value["length"]
        if not isinstance(length, int) or isinstance(length, bool) or length < 0:
            raise ValueError("QRF chain index identity length must be >= 0.")
        strings = {
            key: value[key] for key in ("class_name", "dtype", "names_repr", "sha256")
        }
        if any(not isinstance(item, str) for item in strings.values()):
            raise ValueError("QRF chain index identity metadata must be strings.")
        digest = strings["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("QRF chain index identity sha256 is malformed.")
        return cls(length=length, **strings)


def _index_identity(index: pd.Index) -> _IndexIdentity:
    """Return a stable, row-order-sensitive identity for ``index``."""
    hashes = pd.util.hash_pandas_object(index, index=False, categorize=False).to_numpy(
        dtype="<u8", copy=False
    )
    digest = hashlib.sha256()
    digest.update(hashes.tobytes(order="C"))
    return _IndexIdentity(
        length=len(index),
        class_name=type(index).__name__,
        dtype=str(index.dtype),
        names_repr=repr(tuple(index.names)),
        sha256=digest.hexdigest(),
    )


def _resolve_groups(table: pd.DataFrame, groups: object) -> np.ndarray | None:
    """Fold-grouping codes, one per donor row: ``None``, a column name or a vector.

    Rows with the same code are dealt to the same fold of a cross-fitted gate,
    so a household's members never train a fold gate that scores one of them.
    """
    if groups is None:
        return None
    if isinstance(groups, str):
        if groups not in table.columns:
            raise ValueError(f"groups column {groups!r} is not in the fit input.")
        if duplicated_column_labels(table, [groups]):
            raise ValueError(
                f"groups column label {groups!r} names more than one column, so "
                "the fit cannot tell which column holds the groups. Rename or "
                "drop the duplicate before fitting."
            )
        values = table[groups]
    else:
        values = pd.Series(np.asarray(groups))
        if len(values) != len(table):
            raise ValueError(
                f"groups has {len(values)} values for {len(table)} fit rows."
            )
    if values.isna().any():
        raise ValueError("groups must name a group for every fit row.")
    codes, _ = pd.factorize(values, sort=True)
    return codes.astype(np.int64)


def _groups_identity(groups: np.ndarray | None) -> str | None:
    """Fingerprint the fold grouping for safe resume checks."""
    if groups is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(groups).tobytes(order="C")).hexdigest()


def _weight_identity(weights: np.ndarray | None) -> str:
    """Fingerprint the exact resolved fit weights for safe resume checks."""
    if weights is None:
        return "none"
    values = np.asarray(weights)
    digest = hashlib.sha256()
    digest.update(values.dtype.str.encode("ascii"))
    digest.update(str(values.shape).encode("ascii"))
    digest.update(np.ascontiguousarray(values).tobytes(order="C"))
    return digest.hexdigest()


def _rng_state_json(rng: np.random.Generator) -> str:
    """Serialize a generator state to immutable canonical JSON text."""
    return json.dumps(
        rng.bit_generator.state,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _rng_from_state_json(value: str, *, stream: str) -> np.random.Generator:
    """Restore a generator from a chain state's canonical JSON text."""
    try:
        state = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"QRF chain {stream} RNG state is not valid JSON.") from exc
    if not isinstance(state, dict) or state.get("bit_generator") != "PCG64":
        raise ValueError(f"QRF chain {stream} RNG state must describe NumPy PCG64.")
    rng = np.random.default_rng()
    try:
        rng.bit_generator.state = state
    except (TypeError, ValueError) as exc:
        raise ValueError(f"QRF chain {stream} RNG state is invalid.") from exc
    return rng


@dataclass(frozen=True)
class QRFChainState:
    """Immutable checkpoint state for a target-at-a-time QRF chain.

    The state deliberately contains no frame, fitted model, or mutable NumPy
    object. It records the exact model configuration and chain order, the
    completed target prefix, donor/recipient row identities, resolved weight
    identity, and *separate* fit/draw RNG states. :meth:`to_dict` output can be
    passed through ``json.dumps``/``json.loads`` and restored with
    :meth:`from_dict` between subprocesses.

    Donor priors are never stored here: each target fit reads the observed prior
    targets from the donor input. Recipient priors are likewise external and
    must be supplied to :meth:`RegimeGatedQRF.fit_draw_next` as the exact raw
    draw prefix, allowing a build to checkpoint them losslessly.

    The gate calibration is written into the model configuration only when it
    is not :attr:`GateCalibration.IN_SAMPLE`, and the fold grouping's
    fingerprint only when the chain was started with ``groups``, so the state
    of an in-sample, ungrouped chain, and any state written before either
    existed, reads the same.

    ``fit_n_jobs`` records the ``POPULACE_FIT_N_JOBS`` value in force when the
    chain started. It stays in :meth:`to_dict`, so saved states keep their
    bytes, but it takes no part in equality and no step compares it: each step
    fits with the live value, and the thread count changes no draw.
    """

    predictors: tuple[str, ...]
    targets: tuple[str, ...]
    completed_targets: tuple[str, ...]
    entity: str | None
    weight_kind: str
    weight_sha256: str
    n_estimators: int
    zero_atol: float
    max_samples_leaf: int | float | None
    max_samples_leaf_kind: str
    seed: int
    fit_n_jobs: int = field(compare=False)
    donor_index: _IndexIdentity
    recipient_index: _IndexIdentity | None
    fit_rng_state_json: str
    draw_rng_state_json: str
    schema_version: int = _CHAIN_STATE_SCHEMA_VERSION
    gate_calibration: str = GateCalibration.IN_SAMPLE
    groups_sha256: str | None = None

    def __post_init__(self) -> None:
        """Reject malformed or internally inconsistent checkpoint state."""
        if self.schema_version != _CHAIN_STATE_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported QRF chain state schema_version "
                f"{self.schema_version}; expected {_CHAIN_STATE_SCHEMA_VERSION}."
            )
        if not self.predictors or not self.targets:
            raise ValueError("QRF chain state requires predictors and targets.")
        if len(set(self.predictors)) != len(self.predictors):
            raise ValueError("QRF chain state predictors contain duplicates.")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("QRF chain state targets contain duplicates.")
        if set(self.predictors) & set(self.targets):
            raise ValueError("QRF chain state predictors and targets overlap.")
        expected_prefix = self.targets[: len(self.completed_targets)]
        if self.completed_targets != expected_prefix:
            raise ValueError(
                "QRF chain completed_targets must be an exact target-order prefix; "
                f"expected {expected_prefix}, got {self.completed_targets}."
            )
        if len(self.completed_targets) > len(self.targets):
            raise ValueError("QRF chain completed target prefix is too long.")
        expected_leaf_kind = (
            "none"
            if self.max_samples_leaf is None
            else "int"
            if isinstance(self.max_samples_leaf, int)
            and not isinstance(self.max_samples_leaf, bool)
            else "float"
            if isinstance(self.max_samples_leaf, float)
            else "invalid"
        )
        if self.max_samples_leaf_kind != expected_leaf_kind:
            raise ValueError(
                "QRF chain max_samples_leaf kind/value mismatch: "
                f"{self.max_samples_leaf_kind!r} vs {self.max_samples_leaf!r}."
            )
        # JSON reads NaN and Infinity back as floats, so a checkpoint can carry
        # a tolerance the constructor would refuse.
        try:
            _check_zero_atol(self.zero_atol)
        except (TypeError, ValueError) as error:
            raise ValueError(f"QRF chain zero_atol is invalid: {error}") from None
        if self.gate_calibration not in _GATE_CALIBRATIONS:
            raise ValueError(
                f"QRF chain gate_calibration {self.gate_calibration!r} is not one "
                f"of {sorted(_GATE_CALIBRATIONS)}."
            )
        if self.groups_sha256 is not None and (
            len(self.groups_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.groups_sha256)
        ):
            raise ValueError("QRF chain groups_sha256 is malformed.")
        _rng_from_state_json(self.fit_rng_state_json, stream="fit")
        _rng_from_state_json(self.draw_rng_state_json, stream="draw")

    @property
    def next_target(self) -> str | None:
        """The next target in the locked order, or ``None`` when complete."""
        if self.is_complete:
            return None
        return self.targets[len(self.completed_targets)]

    @property
    def is_complete(self) -> bool:
        """Whether every target in the locked order has been fit and drawn."""
        return len(self.completed_targets) == len(self.targets)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-roundtrippable checkpoint mapping."""
        model_config: dict[str, object] = {
            "n_estimators": self.n_estimators,
            "zero_atol": self.zero_atol,
            "max_samples_leaf": self.max_samples_leaf,
            "max_samples_leaf_kind": self.max_samples_leaf_kind,
            "seed": self.seed,
            "fit_n_jobs": self.fit_n_jobs,
        }
        if self.gate_calibration != GateCalibration.IN_SAMPLE:
            model_config["gate_calibration"] = self.gate_calibration
        grouping = (
            {} if self.groups_sha256 is None else {"groups_sha256": self.groups_sha256}
        )
        return {
            "schema_version": self.schema_version,
            "predictors": list(self.predictors),
            "targets": list(self.targets),
            "completed_targets": list(self.completed_targets),
            "entity": self.entity,
            "weight_kind": self.weight_kind,
            "weight_sha256": self.weight_sha256,
            **grouping,
            "model_config": model_config,
            "donor_index": self.donor_index.to_dict(),
            "recipient_index": (
                None if self.recipient_index is None else self.recipient_index.to_dict()
            ),
            "fit_rng_state": json.loads(self.fit_rng_state_json),
            "draw_rng_state": json.loads(self.draw_rng_state_json),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> QRFChainState:
        """Restore and validate state produced by :meth:`to_dict`."""
        expected = {
            "schema_version",
            "predictors",
            "targets",
            "completed_targets",
            "entity",
            "weight_kind",
            "weight_sha256",
            "model_config",
            "donor_index",
            "recipient_index",
            "fit_rng_state",
            "draw_rng_state",
        }
        if set(value) not in (expected, expected | {"groups_sha256"}):
            raise ValueError(
                "QRF chain state keys must be exactly "
                f"{sorted(expected)}, optionally with 'groups_sha256', "
                f"got {sorted(value)}."
            )
        groups_sha256 = value.get("groups_sha256")
        if groups_sha256 is not None and not isinstance(groups_sha256, str):
            raise ValueError("QRF chain groups_sha256 must be a string.")

        def names(key: str) -> tuple[str, ...]:
            raw = value[key]
            if not isinstance(raw, list) or any(not isinstance(x, str) for x in raw):
                raise ValueError(f"QRF chain state {key} must be a list of strings.")
            return tuple(raw)

        config = value["model_config"]
        if not isinstance(config, Mapping):
            raise ValueError("QRF chain state model_config must be an object.")
        config_keys = {
            "n_estimators",
            "zero_atol",
            "max_samples_leaf",
            "max_samples_leaf_kind",
            "seed",
            "fit_n_jobs",
        }
        if set(config) not in (config_keys, config_keys | {"gate_calibration"}):
            raise ValueError(
                "QRF chain model_config keys must be exactly "
                f"{sorted(config_keys)}, optionally with 'gate_calibration', "
                f"got {sorted(config)}."
            )
        gate_calibration = config.get("gate_calibration", GateCalibration.IN_SAMPLE)
        if not isinstance(gate_calibration, str):
            raise ValueError("QRF chain gate_calibration must be a string.")
        donor_index = value["donor_index"]
        recipient_index = value["recipient_index"]
        if not isinstance(donor_index, Mapping):
            raise ValueError("QRF chain donor_index must be an object.")
        if recipient_index is not None and not isinstance(recipient_index, Mapping):
            raise ValueError("QRF chain recipient_index must be null or an object.")
        entity = value["entity"]
        if entity is not None and not isinstance(entity, str):
            raise ValueError("QRF chain entity must be null or a string.")
        string_fields = ("weight_kind", "weight_sha256")
        if any(not isinstance(value[key], str) for key in string_fields):
            raise ValueError("QRF chain weight metadata must be strings.")

        # Keep JSON's int and float spellings distinct: max_samples_leaf=1 and
        # 1.0 have different sklearn semantics even though Python says they are
        # equal, so the explicit kind field is load-bearing.
        n_estimators = config["n_estimators"]
        seed = config["seed"]
        fit_n_jobs = config["fit_n_jobs"]
        zero_atol = config["zero_atol"]
        if not isinstance(n_estimators, int) or isinstance(n_estimators, bool):
            raise ValueError("QRF chain n_estimators must be an integer.")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("QRF chain seed must be an integer.")
        if (
            not isinstance(fit_n_jobs, int)
            or isinstance(fit_n_jobs, bool)
            or fit_n_jobs == 0
            or fit_n_jobs < -1
        ):
            raise ValueError("QRF chain fit_n_jobs must be -1 or a positive integer.")
        if not isinstance(zero_atol, (int, float)) or isinstance(zero_atol, bool):
            raise ValueError("QRF chain zero_atol must be numeric.")
        leaf = config["max_samples_leaf"]
        leaf_kind = config["max_samples_leaf_kind"]
        if not isinstance(leaf_kind, str):
            raise ValueError("QRF chain max_samples_leaf_kind must be a string.")

        fit_rng_state = json.dumps(
            value["fit_rng_state"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        draw_rng_state = json.dumps(
            value["draw_rng_state"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return cls(
            schema_version=value["schema_version"],
            predictors=names("predictors"),
            targets=names("targets"),
            completed_targets=names("completed_targets"),
            entity=entity,
            weight_kind=value["weight_kind"],
            weight_sha256=value["weight_sha256"],
            n_estimators=n_estimators,
            zero_atol=float(zero_atol),
            max_samples_leaf=leaf,
            max_samples_leaf_kind=leaf_kind,
            seed=seed,
            fit_n_jobs=fit_n_jobs,
            donor_index=_IndexIdentity.from_dict(donor_index),
            recipient_index=(
                None
                if recipient_index is None
                else _IndexIdentity.from_dict(recipient_index)
            ),
            fit_rng_state_json=fit_rng_state,
            draw_rng_state_json=draw_rng_state,
            gate_calibration=gate_calibration,
            groups_sha256=groups_sha256,
        )


@dataclass(frozen=True)
class QRFChainStepResult:
    """One raw target draw plus the state *after* that target completed.

    ``state`` is the advanced state and is the one checkpoint callers must
    persist for the next subprocess; it is not the predecessor state passed to
    :meth:`RegimeGatedQRF.fit_draw_next`.

    Attributes:
        target: The target just fit and drawn.
        raw_draw: Positionally aligned float64 recipient draws. The array is
            read-only so checkpoint code cannot accidentally mutate the result.
        state: Chain state after this target, ready for the next subprocess.
        regime: The target's detected :class:`Regime`.
        weight_kind: The resolved donor fit weight kind.
        fitted: The step's fitted model as a one-target
            :class:`FittedRegimeGatedQRF` view (predictors = the chained prefix,
            targets = ``[target]``), so a caller can re-draw this target from
            caller-owned uniforms (:meth:`FittedRegimeGatedQRF.predict_from_uniforms`,
            :meth:`FittedRegimeGatedQRF.predict_positive_from_uniforms`) without
            refitting. ``None`` only for results built before the view existed.
    """

    target: str
    raw_draw: np.ndarray
    state: QRFChainState
    regime: str
    weight_kind: str
    fitted: FittedRegimeGatedQRF | None = None


@dataclass(frozen=True)
class _ResolvedFitInput:
    """One fit input after the shared entity/weight resolution path."""

    entity: str | None
    table: pd.DataFrame
    weights: np.ndarray | None
    weight_kind: str


def _require_fit_rows(table: pd.DataFrame, entity: str | None) -> None:
    """Refuse a fit table with no rows, as the graph's QRF kernel does."""
    if len(table) == 0:
        where = "the DataFrame" if entity is None else f"entity {entity!r}"
        raise ValueError(
            f"A QRF fit needs at least one donor row; {where} has none. With no "
            "donors every target would fit as degenerate zero and impute 0 for "
            "every recipient."
        )


def _resolve_qrf_fit_input(
    frame_or_df: Frame | pd.DataFrame,
    predictors: list[str],
    targets: list[str],
    weights: WeightSpec,
) -> _ResolvedFitInput:
    """Resolve the two QRF front doors identically for all fit modes.

    Raises:
        ValueError: Beyond the column and weight checks, if the fit table has
            no rows: an empty donor table would otherwise fit every target as
            degenerate zero and impute 0 for every recipient.
    """
    if isinstance(frame_or_df, Frame):
        entity = predictors_targets_entity(frame_or_df, predictors, targets)
        table = frame_or_df.table(entity)
        _require_fit_rows(table, entity)
        weight_values = resolve_fit_weights(frame_or_df, entity, weights)
    else:
        entity = None
        dataframe_fit_columns(frame_or_df, predictors, targets)
        table = frame_or_df
        _require_fit_rows(table, entity)
        weight_values = resolve_dataframe_fit_weights(
            frame_or_df, weights, predictors=predictors, targets=targets
        )
    weight_kind = resolved_weight_kind(frame_or_df, entity, weight_values)
    _validate_targets_finite(table, targets)
    return _ResolvedFitInput(entity, table, weight_values, weight_kind)


def _max_samples_leaf_kind(value: int | float | None) -> str:
    """Return the type tag needed to distinguish sklearn's int/float modes."""
    if value is None:
        return "none"
    if isinstance(value, int) and not isinstance(value, bool):
        return "int"
    if isinstance(value, float):
        return "float"
    return "invalid"


def _validate_uniform_mapping(
    name: str,
    supplied: object,
    targets: Sequence[str],
    n: int,
) -> dict[str, np.ndarray]:
    """Check one per-target uniform mapping: exact targets, shape, ``[0, 1)``."""
    if not isinstance(supplied, Mapping) or set(supplied) != set(targets):
        raise ValueError(f"{name} must contain exactly the fitted targets.")
    arrays: dict[str, np.ndarray] = {}
    for target in targets:
        raw = np.asarray(supplied[target])
        if raw.dtype.kind not in "iuf":
            raise ValueError(
                f"{name}[{target!r}] uniforms must be real numeric arrays."
            )
        values = np.asarray(raw, dtype=np.float64)
        if values.shape != (n,):
            raise ValueError(f"{name}[{target!r}] must have shape ({n},).")
        if not np.isfinite(values).all() or ((values < 0) | (values >= 1)).any():
            raise ValueError(f"{name}[{target!r}] uniforms must be in [0, 1).")
        arrays[target] = values
    return arrays


def _gate_proba(
    gate: HistGradientBoostingClassifier | _CrossFittedGate, x: np.ndarray
) -> np.ndarray:
    """The gate's class probabilities, one row per feature row.

    sklearn refuses a predict on zero rows, so an empty batch gets an empty
    ``(0, n_classes)`` matrix here and flows through every draw path like any
    other batch: it consumes no uniforms and still honours released forests.
    """
    if len(x) == 0:
        return np.zeros((0, len(gate.classes_)), dtype=np.float64)
    return np.asarray(gate.predict_proba(x))


def _gate_draw_with_rng(
    gate: HistGradientBoostingClassifier | _CrossFittedGate,
    features: pd.DataFrame,
    columns: tuple[str, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw sign classes from a fitted gate using the supplied RNG stream."""
    x = features.loc[:, list(columns)].to_numpy(dtype=np.float64)
    proba = _gate_proba(gate, x)
    cumulative = np.cumsum(proba, axis=1)
    u = rng.random(len(x))
    chosen = (cumulative >= u[:, None]).argmax(axis=1)
    return np.asarray(gate.classes_)[chosen]


def _draw_target_with_rng(
    features: pd.DataFrame,
    model: _TargetModel,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one target through its regime pipeline with an explicit RNG.

    Both monolithic prediction and targetwise subprocess steps call this helper,
    pinning RNG consumption and draw semantics to one implementation.
    """
    if model is _RELEASED:
        raise RuntimeError(
            "This target's fitted forests were released by a prior "
            "predict(release_models=True) call; refit or predict without "
            "releasing to draw again."
        )
    n = len(features)
    if model.regime == Regime.DEGENERATE_ZERO:
        return np.zeros(n, dtype=np.float64)

    quantiles = rng.random(n)
    if model.regime == Regime.POSITIVE_ONLY:
        return model.positive.draw(features, quantiles)
    if model.regime == Regime.NEGATIVE_ONLY:
        return model.negative.draw(features, quantiles)

    signs = _gate_draw_with_rng(model.gate, features, model.columns, rng)
    values = np.zeros(n, dtype=np.float64)
    pos_mask = signs == 1
    neg_mask = signs == -1
    if pos_mask.any() and model.positive is not None:
        values[pos_mask] = model.positive.draw(
            features.loc[pos_mask], quantiles[pos_mask]
        )
    if neg_mask.any() and model.negative is not None:
        values[neg_mask] = model.negative.draw(
            features.loc[neg_mask], quantiles[neg_mask]
        )
    return values


#: Regimes that fit a positive-magnitude forest and can therefore draw an
#: amount conditional on the target being positive.
_POSITIVE_FOREST_REGIMES = frozenset(
    {
        Regime.THREE_SIGN,
        Regime.ZERO_INFLATED_POSITIVE,
        Regime.SIGN_ONLY,
        Regime.POSITIVE_ONLY,
    }
)


def _draw_positive_from_uniforms(
    features: pd.DataFrame,
    model: _TargetModel,
    quantiles: np.ndarray,
    *,
    target: str,
) -> np.ndarray:
    """Draw from the positive-magnitude forest only, bypassing the sign gate.

    The amount is the conditional distribution among donors with a positive
    value, at each row's quantile. Regimes without a positive forest are
    refused by name rather than silently drawing zeros.
    """
    if model is _RELEASED:
        raise RuntimeError("This target's fitted forests were released; refit to draw.")
    if model.regime not in _POSITIVE_FOREST_REGIMES or model.positive is None:
        raise ValueError(
            f"Target {target!r} has regime {model.regime!r}, which fits no "
            "positive-magnitude forest; a conditional-on-positive draw is undefined."
        )
    return model.positive.draw(features, quantiles)


def _draw_target_from_uniforms(
    features: pd.DataFrame,
    model: _TargetModel,
    quantiles: np.ndarray,
    sign_uniforms: np.ndarray,
) -> np.ndarray:
    """Evaluate a target without consuming or replacing any model RNG state."""
    if model is _RELEASED:
        raise RuntimeError("This target's fitted forests were released; refit to draw.")
    if model.regime == Regime.DEGENERATE_ZERO:
        return np.zeros(len(features), dtype=np.float64)
    if model.regime == Regime.POSITIVE_ONLY:
        return model.positive.draw(features, quantiles)
    if model.regime == Regime.NEGATIVE_ONLY:
        return model.negative.draw(features, quantiles)
    x = features.loc[:, list(model.columns)].to_numpy(dtype=np.float64)
    cumulative = np.cumsum(_gate_proba(model.gate, x), axis=1)
    # Uniforms occupy [0, 1): strict comparison skips zero-probability classes
    # even at u=0. Close the final CDF bin against floating-point roundoff.
    cumulative[:, -1] = 1.0
    chosen = (cumulative > sign_uniforms[:, None]).argmax(axis=1)
    signs = np.asarray(model.gate.classes_)[chosen]
    values = np.zeros(len(features), dtype=np.float64)
    for sign, forest in ((1, model.positive), (-1, model.negative)):
        mask = signs == sign
        if mask.any() and forest is not None:
            values[mask] = forest.draw(features.loc[mask], quantiles[mask])
    return values


class RegimeGatedQRF:
    """The canonical :class:`~microcosm.fit.model.ConditionalModel`.

    Fits a regime-gated, sequentially-chained quantile-regression-forest model
    of ``P(targets | predictors)`` over a :class:`~microcosm.frame.Frame` — or a
    plain :class:`pandas.DataFrame` with explicit weights — with the weights
    materialized by weighted bootstrap. See the module docstring for the three
    mechanisms (weighted bootstrap, regime gates, chaining) and the two front
    doors.

    Args:
        n_estimators: Trees per forest.
        zero_atol: Magnitudes at or below this count as zeros in regime
            detection.
        max_samples_leaf: Samples retained per forest leaf for the conditional.
            ``None`` (the default here) keeps **all** leaf samples, so the
            per-row conditional reflects the full leaf population; the
            quantile-forest default of ``1`` keeps only one sample per leaf,
            thinning each row's conditional to ~``n_estimators`` atoms and
            undershooting tail mass (roughly halving the share above a high
            threshold). Pass an int/float to cap the leaf sample, matching the
            quantile-forest semantics.
        seed: Base random seed. Controls the weighted-bootstrap resample, the
            forest randomness, and the per-row draw quantiles, so a fixed seed
            makes a freshly fitted model's first draw reproducible.
        gate_calibration: How each sign gate's probabilities are calibrated, a
            :class:`GateCalibration` name. ``"in_sample"`` (the default) is
            the gate as fitted; ``"cross_fitted"`` fits a gate per fold and
            maps them by a calibration fitted on their out-of-fold scores, so a
            rare class is drawn at its rate on rows the gate was not fitted to.
            The forests and every draw uniform are the same either way; only
            the gates' probabilities move.
        gate_level_columns: Predictor columns whose levels a cross-fitted
            gate's calibration offsets on their own, so the calibrated
            probabilities' weighted mean equals each class's weighted rate
            within each supported level of each column, not only over all rows
            (microcosm#1276). An entry is a column, whose levels are its
            values, or a one-hot categorical's columns as a group (a sequence
            of names), whose levels are its categories. In each the heaviest
            level is the reference, so the offsets are identified, and a level
            with fewer than 30 rows of some sign class shares the reference's
            offsets. :meth:`FittedRegimeGatedQRF.gate_level_reports` records
            what each gate's level fit came to. Empty (the default) leaves the
            calibration as it is. Only with a cross-fitted calibration, and
            not yet in the checkpointed chain (:meth:`start_chain`).

    Raises:
        ValueError: If ``gate_calibration`` names no :class:`GateCalibration`,
            ``gate_level_columns`` names a column twice, holds an empty group
            or comes without a cross-fitted calibration, ``n_estimators``
            falls short of 1, ``seed`` is negative, or ``zero_atol`` is not
            finite or is negative.
        TypeError: If ``n_estimators`` or ``seed`` is not an integer (a bool
            or a float such as ``1.9`` would otherwise alias to another seed),
            or ``zero_atol`` is not a real number.
    """

    def __init__(
        self,
        *,
        n_estimators: int = DEFAULT_N_ESTIMATORS,
        zero_atol: float = DEFAULT_ZERO_ATOL,
        max_samples_leaf: int | float | None = None,
        seed: int = 0,
        gate_calibration: str = GateCalibration.IN_SAMPLE,
        gate_level_columns: Sequence[str | Sequence[str]] = (),
    ) -> None:
        if gate_calibration not in _GATE_CALIBRATIONS:
            raise ValueError(
                f"gate_calibration {gate_calibration!r} is not one of "
                f"{sorted(_GATE_CALIBRATIONS)}."
            )
        groups = tuple(
            (entry,) if isinstance(entry, str) else tuple(entry)
            for entry in gate_level_columns
        )
        if any(
            not group or any(not isinstance(column, str) for column in group)
            for group in groups
        ):
            raise ValueError(
                "gate_level_columns must name columns as strings, and a one-hot "
                "categorical's columns as a non-empty group of them."
            )
        names = [column for group in groups for column in group]
        if len(set(names)) != len(names):
            raise ValueError(
                f"gate_level_columns repeats a column: {list(gate_level_columns)}."
            )
        level_columns = tuple(
            group[0] if isinstance(entry, str) else group
            for entry, group in zip(gate_level_columns, groups, strict=True)
        )
        if level_columns and gate_calibration not in _CROSS_FITTED_CALIBRATIONS:
            raise ValueError(
                "gate_level_columns needs a cross-fitted gate_calibration, got "
                f"{gate_calibration!r}."
            )
        self.n_estimators = validated_integer(
            n_estimators, name="n_estimators", minimum=1
        )
        _check_zero_atol(zero_atol)
        self.zero_atol = float(zero_atol)
        self.max_samples_leaf = max_samples_leaf
        self.seed = validated_integer(seed, name="seed", minimum=0)
        self.gate_calibration = gate_calibration
        self.gate_level_columns = level_columns
        self._gate_level_groups = groups

    def fit(
        self,
        frame_or_df: Frame | pd.DataFrame,
        predictors: list[str],
        targets: list[str],
        *,
        weights: WeightSpec = DESIGN_WEIGHTS,
        groups: str | Sequence[object] | np.ndarray | None = None,
    ) -> FittedRegimeGatedQRF:
        """Fit the conditional model. See
        :meth:`~microcosm.fit.model.ConditionalModel.fit`.

        On a Frame: resolves the single entity owning the predictors and
        targets and reads its typed weights per ``weights`` (``"none"`` is the
        only unweighted path). On a DataFrame: validates the columns and
        resolves the *explicit* ``weights`` — a weight column name, a weight
        vector, or ``"none"``; omitting them raises, because a bare table has
        no typed weights to default to. Either way it then detects each
        target's regime structurally and grows the gated, weighted-bootstrap
        forests in chain order.

        ``groups`` (a column of the fit input or a vector, one entry per row)
        deals whole groups, such as a household's members, to the same fold of
        a cross-fitted gate; it is unused by the in-sample gate.

        Raises:
            ValueError: If predictors/targets are empty, span more than one
                entity (Frame) or are missing from the columns, request a
                weight spec the input cannot resolve, a target column
                contains non-finite (NaN/inf) values, the rows a forest is
                grown on hold a missing (NaN) predictor value, or ``groups``
                does not name a group for every row. Messages name the
                culprits.
        """
        predictors = list(predictors)
        targets = list(targets)
        missing_levels = [
            column
            for group in self._gate_level_groups
            for column in group
            if column not in predictors
        ]
        if missing_levels:
            raise ValueError(
                f"gate_level_columns {missing_levels} are not among the predictors "
                f"{predictors}."
            )
        resolved = _resolve_qrf_fit_input(frame_or_df, predictors, targets, weights)
        group_codes = _resolve_groups(resolved.table, groups)

        # Split the model seed into two independent streams: one drives the
        # fit (bootstrap resample, forest randomness, gate random_state), the
        # other drives the predict-time draw quantiles. Seeding both from the
        # same seed (as before) made the draw uniforms bit-identical to the
        # gate's bootstrap-selection uniforms — the draws were not independent
        # of the fit's resampling. SeedSequence.spawn keeps both reproducible
        # from the one model seed, so determinism is preserved.
        fit_seed, draw_seed = np.random.SeedSequence(self.seed).spawn(2)
        rng = np.random.default_rng(fit_seed)

        target_models: dict[str, _TargetModel] = {}
        for position, target in enumerate(targets):
            chained = (*predictors, *targets[:position])
            y = resolved.table[target].to_numpy(dtype=np.float64)
            features = resolved.table.loc[:, list(chained)].to_numpy(dtype=np.float64)
            target_models[target] = self._fit_target(
                target=target,
                features=features,
                y=y,
                columns=chained,
                weights=resolved.weights,
                rng=rng,
                groups=group_codes,
            )

        return FittedRegimeGatedQRF(
            entity=resolved.entity,
            predictors=predictors,
            targets=targets,
            target_models=target_models,
            zero_atol=self.zero_atol,
            draw_seed=draw_seed,
            weight_kind=resolved.weight_kind,
        )

    def start_chain(
        self,
        frame_or_df: Frame | pd.DataFrame,
        predictors: list[str],
        targets: list[str],
        *,
        weights: WeightSpec = DESIGN_WEIGHTS,
        groups: str | Sequence[object] | np.ndarray | None = None,
    ) -> QRFChainState:
        """Initialize a safe target-at-a-time chain checkpoint.

        This performs the same entity, column, target-finiteness, and weight
        resolution as :meth:`fit`, then locks the donor row order, resolved
        weights, fold grouping (``groups``, as in :meth:`fit`), exact model
        configuration, target order, and independent fit and draw RNG streams
        into immutable JSON-roundtrippable state. No model is fit until
        :meth:`fit_draw_next`.
        """
        if self.gate_level_columns:
            raise ValueError(
                "The checkpointed QRF chain does not carry gate_level_columns yet; "
                "fit the whole chain with fit() instead."
            )
        predictors = list(predictors)
        targets = list(targets)
        resolved = _resolve_qrf_fit_input(frame_or_df, predictors, targets, weights)
        group_codes = _resolve_groups(resolved.table, groups)
        fit_seed, draw_seed = np.random.SeedSequence(self.seed).spawn(2)
        fit_rng = np.random.default_rng(fit_seed)
        draw_rng = np.random.default_rng(draw_seed)
        return QRFChainState(
            predictors=tuple(predictors),
            targets=tuple(targets),
            completed_targets=(),
            entity=resolved.entity,
            weight_kind=resolved.weight_kind,
            weight_sha256=_weight_identity(resolved.weights),
            n_estimators=self.n_estimators,
            zero_atol=self.zero_atol,
            max_samples_leaf=self.max_samples_leaf,
            max_samples_leaf_kind=_max_samples_leaf_kind(self.max_samples_leaf),
            seed=self.seed,
            fit_n_jobs=_fit_n_jobs(),
            donor_index=_index_identity(resolved.table.index),
            recipient_index=None,
            fit_rng_state_json=_rng_state_json(fit_rng),
            draw_rng_state_json=_rng_state_json(draw_rng),
            gate_calibration=self.gate_calibration,
            groups_sha256=_groups_identity(group_codes),
        )

    def fit_draw_next(
        self,
        frame_or_df: Frame | pd.DataFrame,
        recipient_predictors: Frame | pd.DataFrame,
        raw_prior_draws: pd.DataFrame,
        *,
        state: QRFChainState,
        weights: WeightSpec = DESIGN_WEIGHTS,
        quantiles: np.ndarray | None = None,
        sign_uniforms: np.ndarray | None = None,
        groups: str | Sequence[object] | np.ndarray | None = None,
    ) -> QRFChainStepResult:
        """Fit and draw exactly the next target in a checkpointed chain.

        Fit features use the donor's *observed* completed-target prefix. Draw
        features use ``raw_prior_draws`` — never finalized, snapped, or
        otherwise post-processed values — so targetwise subprocesses preserve
        the monolithic chain's conditioning semantics bit for bit.

        Every call re-runs the ordinary input/weight resolution and refuses
        model-config drift, target-prefix drift, donor/recipient row reordering,
        weight or fold-grouping drift (``groups`` must be what
        :meth:`start_chain` took), an entity/front-door change, or non-float64
        raw priors.

        ``quantiles`` and ``sign_uniforms`` (both or neither) are caller-owned
        uniforms, one in ``[0, 1)`` per recipient row. With them the step draws
        as :meth:`FittedRegimeGatedQRF.predict_from_uniforms` does and leaves
        the chain's draw stream where it was, so a row's draw depends on its
        own uniforms and features only: keyed on stable record identities,
        adding, dropping or reordering other recipients moves no row's draw.
        Without them the step consumes the chain's positional draw stream.

        Returns:
            A result whose ``state`` is the state *after* this target and must
            be checkpointed for the next subprocess.
        """
        if not isinstance(state, QRFChainState):
            raise TypeError("state must be a QRFChainState.")
        self._validate_chain_config(state)
        if state.is_complete:
            raise ValueError("QRF chain is already complete; there is no next target.")

        predictors = list(state.predictors)
        targets = list(state.targets)
        resolved = _resolve_qrf_fit_input(frame_or_df, predictors, targets, weights)
        self._validate_chain_donor(state, resolved)
        group_codes = _resolve_groups(resolved.table, groups)
        if _groups_identity(group_codes) != state.groups_sha256:
            raise ValueError(
                "QRF chain fold grouping changed since start_chain: pass the same "
                "groups to every step."
            )
        recipient = self._chain_recipient_table(recipient_predictors, state)
        recipient_identity = _index_identity(recipient.index)
        if state.recipient_index is not None and (
            recipient_identity != state.recipient_index
        ):
            raise ValueError(
                "QRF chain recipient index/order changed since the first target."
            )
        self._validate_raw_prior_draws(raw_prior_draws, recipient.index, state)

        position = len(state.completed_targets)
        target = state.targets[position]
        chained = (*state.predictors, *state.completed_targets)
        fit_rng = _rng_from_state_json(state.fit_rng_state_json, stream="fit")
        draw_rng = _rng_from_state_json(state.draw_rng_state_json, stream="draw")
        target_model = self._fit_target(
            target=target,
            features=resolved.table.loc[:, list(chained)].to_numpy(dtype=np.float64),
            y=resolved.table[target].to_numpy(dtype=np.float64),
            columns=chained,
            weights=resolved.weights,
            rng=fit_rng,
            groups=group_codes,
        )

        augmented = recipient.loc[:, list(state.predictors)].copy()
        for prior in state.completed_targets:
            augmented[prior] = raw_prior_draws[prior].to_numpy(
                dtype=np.float64, copy=False
            )
        if (quantiles is None) != (sign_uniforms is None):
            raise ValueError("Supply both quantiles and sign_uniforms, or neither.")
        if quantiles is None:
            drawn = _draw_target_with_rng(augmented, target_model, draw_rng)
        else:
            supplied = {
                name: _validate_uniform_mapping(
                    name, {target: values}, [target], len(augmented)
                )[target]
                for name, values in (
                    ("quantiles", quantiles),
                    ("sign_uniforms", sign_uniforms),
                )
            }
            drawn = _draw_target_from_uniforms(
                augmented,
                target_model,
                supplied["quantiles"],
                supplied["sign_uniforms"],
            )
        raw_draw = np.asarray(drawn, dtype=np.float64)
        raw_draw.setflags(write=False)
        advanced = replace(
            state,
            completed_targets=(*state.completed_targets, target),
            recipient_index=recipient_identity,
            fit_rng_state_json=_rng_state_json(fit_rng),
            draw_rng_state_json=_rng_state_json(draw_rng),
        )
        # A one-target view of this step's fitted model. Its draw RNG is a
        # fresh child of the model seed keyed by the target position, so the
        # view's own ``predict`` is reproducible without touching the chain's
        # draw stream; caller-owned uniforms are the intended use.
        fitted_view = FittedRegimeGatedQRF(
            entity=resolved.entity,
            predictors=list(chained),
            targets=[target],
            target_models={target: target_model},
            zero_atol=self.zero_atol,
            draw_seed=np.random.SeedSequence(self.seed, spawn_key=(position + 1,)),
            weight_kind=resolved.weight_kind,
        )
        return QRFChainStepResult(
            target=target,
            raw_draw=raw_draw,
            state=advanced,
            regime=target_model.regime,
            weight_kind=resolved.weight_kind,
            fitted=fitted_view,
        )

    def _validate_chain_config(self, state: QRFChainState) -> None:
        """Refuse drift in any setting that can change the draws.

        The fit thread count is not one of them, so a chain may continue under
        another ``POPULACE_FIT_N_JOBS``.
        """
        if self.gate_level_columns:
            raise ValueError(
                "The checkpointed QRF chain does not carry gate_level_columns yet; "
                "fit the whole chain with fit() instead."
            )
        actual = (
            self.n_estimators,
            self.zero_atol,
            self.max_samples_leaf,
            _max_samples_leaf_kind(self.max_samples_leaf),
            self.seed,
            self.gate_calibration,
        )
        expected = (
            state.n_estimators,
            state.zero_atol,
            state.max_samples_leaf,
            state.max_samples_leaf_kind,
            state.seed,
            state.gate_calibration,
        )
        if actual != expected or actual[3] != expected[3]:
            raise ValueError(
                "QRF chain model configuration changed across subprocesses: "
                f"expected {expected}, got {actual}."
            )

    @staticmethod
    def _validate_chain_donor(
        state: QRFChainState, resolved: _ResolvedFitInput
    ) -> None:
        """Refuse donor front-door, row-order, or resolved-weight drift."""
        if resolved.entity != state.entity:
            raise ValueError(
                "QRF chain donor entity/input kind changed: expected "
                f"{state.entity!r}, got {resolved.entity!r}."
            )
        if _index_identity(resolved.table.index) != state.donor_index:
            raise ValueError("QRF chain donor index/order changed since start_chain.")
        if resolved.weight_kind != state.weight_kind:
            raise ValueError(
                "QRF chain resolved weight kind changed: expected "
                f"{state.weight_kind!r}, got {resolved.weight_kind!r}."
            )
        if _weight_identity(resolved.weights) != state.weight_sha256:
            raise ValueError("QRF chain resolved weight values/order changed.")

    @staticmethod
    def _chain_recipient_table(
        recipient_predictors: Frame | pd.DataFrame, state: QRFChainState
    ) -> pd.DataFrame:
        """Resolve recipient predictors with the ordinary predict semantics."""
        if isinstance(recipient_predictors, Frame):
            if state.entity is None:
                raise ValueError(
                    "This QRF chain was started on a plain DataFrame, so it has "
                    "no entity to read from a recipient Frame."
                )
            table = recipient_predictors.table(state.entity)
            kind = "frame"
        else:
            table = recipient_predictors
            kind = "DataFrame"
        missing = [column for column in state.predictors if column not in table]
        if missing:
            raise ValueError(
                f"recipient predictors ({kind}) are missing column(s) {missing}; "
                f"the chain conditions on {list(state.predictors)}."
            )
        return table

    @staticmethod
    def _validate_raw_prior_draws(
        raw_prior_draws: pd.DataFrame,
        recipient_index: pd.Index,
        state: QRFChainState,
    ) -> None:
        """Require the exact ordered float64 raw-recipient target prefix."""
        if not isinstance(raw_prior_draws, pd.DataFrame):
            raise TypeError("raw_prior_draws must be a pandas DataFrame.")
        expected = list(state.completed_targets)
        actual = list(raw_prior_draws.columns)
        if actual != expected:
            raise ValueError(
                "raw_prior_draws columns must be the exact completed target "
                f"prefix in order: expected {expected}, got {actual}."
            )
        if not raw_prior_draws.index.equals(recipient_index):
            raise ValueError(
                "raw_prior_draws index/order must exactly match recipient predictors."
            )
        for target in expected:
            if raw_prior_draws[target].dtype != np.dtype(np.float64):
                raise ValueError(
                    f"raw_prior_draws[{target!r}] must retain float64 raw QRF "
                    f"draws, got {raw_prior_draws[target].dtype}."
                )
            values = raw_prior_draws[target].to_numpy(copy=False)
            if not np.isfinite(values).all():
                raise ValueError(
                    f"raw_prior_draws[{target!r}] contains non-finite values."
                )

    def _fit_target(
        self,
        *,
        target: str,
        features: np.ndarray,
        y: np.ndarray,
        columns: tuple[str, ...],
        weights: np.ndarray | None,
        rng: np.random.Generator,
        groups: np.ndarray | None = None,
    ) -> _TargetModel:
        """Fit the gate and per-sign forests for one numeric target.

        Regimes are structural (unweighted): the fit models every sign the
        donors show, even one the weights give no mass. A weighted forest
        cannot resample a sign whose every row carries zero weight, and the
        weighted gate still keeps that sign among its classes at a vanishing
        probability, so the fit refuses such a target by name before it fits
        anything.

        Raises:
            ValueError: If an observed positive or negative sign carries zero
                total weight.
        """
        regime = detect_regime(y, zero_atol=self.zero_atol)
        if weights is not None:
            for sign, mask in (
                ("positive", y > self.zero_atol),
                ("negative", y < -self.zero_atol),
            ):
                rows = int(mask.sum())
                if rows and not float(weights[mask].sum()) > 0.0:
                    raise ValueError(
                        f"Target {target!r} has {rows} {sign} donor row(s) and "
                        "every one carries zero weight, so a weighted fit has no "
                        f"{sign} amounts to resample, yet the sign gate would "
                        f"still draw the {sign} sign. Give those rows positive "
                        "weight, drop them, or fit with weights='none'."
                    )

        def forest(mask: np.ndarray) -> _Forest:
            sub_weights = None if weights is None else weights[mask]
            return _fit_forest(
                features[mask],
                y[mask],
                columns,
                sub_weights,
                seed=int(rng.integers(0, 2**31 - 1)),
                n_estimators=self.n_estimators,
                max_samples_leaf=self.max_samples_leaf,
                rng=rng,
            )

        if regime == Regime.DEGENERATE_ZERO:
            return _TargetModel(regime, columns, None, None, None)

        if regime in (Regime.POSITIVE_ONLY, Regime.NEGATIVE_ONLY):
            single = forest(np.ones(len(y), dtype=bool))
            return _TargetModel(
                regime,
                columns,
                None,
                single if regime == Regime.POSITIVE_ONLY else None,
                single if regime == Regime.NEGATIVE_ONLY else None,
            )

        # Gated regimes: a sign label per row. The gate is weighted directly by
        # sample_weight (not by bootstrap), so every sign class survives even
        # when one is vanishingly rare under the weights.
        labels = self._sign_labels(y)
        level_positions = tuple(
            tuple(columns.index(column) for column in group)
            for group in self._gate_level_groups
        )
        gate, outcome = self._fit_gate(
            features, labels, weights, rng, groups, level_positions=level_positions
        )
        pos_mask = y > self.zero_atol
        neg_mask = y < -self.zero_atol
        positive = forest(pos_mask) if pos_mask.any() else None
        negative = forest(neg_mask) if neg_mask.any() else None
        return _TargetModel(regime, columns, gate, positive, negative, outcome)

    def _sign_labels(self, y: np.ndarray) -> np.ndarray:
        """Per-row sign code: ``-1`` negative, ``0`` zero, ``1`` positive."""
        labels = np.zeros(len(y), dtype=int)
        labels[y > self.zero_atol] = 1
        labels[y < -self.zero_atol] = -1
        return labels

    def _fit_gate(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        weights: np.ndarray | None,
        rng: np.random.Generator,
        groups: np.ndarray | None = None,
        *,
        level_positions: Sequence[int | Sequence[int]] = (),
    ) -> tuple[HistGradientBoostingClassifier | _CrossFittedGate, str]:
        """Fit the sign-gate classifier, weighting it directly by sample_weight.

        Unlike the forests, the gate is *not* weighted by bootstrap.
        ``HistGradientBoostingClassifier`` honors ``sample_weight`` exactly, so
        passing the weights directly weights the gate's class probabilities
        without resampling. An n-of-n weighted bootstrap would instead delete
        rare low-weight classes entirely — a single positive row at weight 1
        among thousands of zeros at weight 50 is drawn with probability ~4e-5,
        so the resampled labels routinely contain only the zero class and the
        gate could never draw the positive sign (the reproduced gate bug). With
        ``sample_weight`` every training row is present, so every sign class the
        data contains survives into ``classes_``.

        A guard then enforces internal consistency: every sign class present in
        the (unweighted) training labels must appear in the fitted gate's
        ``classes_``. If sklearn ever dropped a class, drawing it at probability
        zero would silently lose that sign, so we raise instead.

        Under :attr:`GateCalibration.CROSS_FITTED` (or its class-balanced
        form, :attr:`GateCalibration.CROSS_FITTED_BALANCED`) the gate is instead a gate
        per fold, calibrated on their out-of-fold probabilities
        (:func:`_cross_fit_gate`, with whole ``groups`` dealt to folds), unless
        a class is too thin to have a row in every fold or a fold's training
        rows carry no weight for a class; then it is the in-sample gate, and
        the returned outcome says why. The fold gates' seeds derive from the
        one seed drawn here, so the fit RNG advances by that single draw either
        way and every forest after the gate is unchanged.

        Args:
            features: The chained predictor matrix for this target's rows.
            labels: Per-row sign codes (``-1`` / ``0`` / ``1``).
            weights: Per-row weights, or ``None`` for an unweighted gate.
            rng: Seeded generator supplying the gate's ``random_state`` (kept
                for fit reproducibility even though no resample is drawn).
            groups: Fold-grouping codes, one per row, or ``None``.
            level_positions: Feature columns, or one-hot groups of them, whose
                levels the cross-fitted calibration offsets on their own
                (``gate_level_columns``).

        Returns:
            ``(gate, outcome)``: the fitted sign-gate classifier, cross-fitted
            when configured and possible, and its :class:`GateOutcome`.

        Raises:
            ValueError: If a sign class present in ``labels`` is absent from the
                fitted gate's ``classes_`` (internal inconsistency).
        """
        seed = int(rng.integers(0, 2**31 - 1))
        gate: HistGradientBoostingClassifier | _CrossFittedGate | None = None
        outcome = GateOutcome.IN_SAMPLE
        if self.gate_calibration in _CROSS_FITTED_CALIBRATIONS:
            if _can_cross_fit(labels, groups):
                gate, outcome = _cross_fit_gate(
                    features,
                    labels,
                    weights,
                    seed,
                    groups,
                    balanced=(
                        self.gate_calibration == GateCalibration.CROSS_FITTED_BALANCED
                    ),
                    level_positions=level_positions,
                )
            else:
                outcome = GateOutcome.THIN_CLASS
        if gate is None:
            gate = _fit_gate_classifier(seed, features, labels, weights, groups)
        training_classes = set(np.unique(labels).tolist())
        fitted_classes = set(np.asarray(gate.classes_).tolist())
        missing = sorted(training_classes - fitted_classes)
        if missing:
            raise ValueError(
                "Sign gate dropped class(es) present in training: "
                f"{missing} are in the training sign labels "
                f"{sorted(training_classes)} but absent from the fitted gate's "
                f"classes_ {sorted(fitted_classes)}. Drawing a missing class at "
                "probability zero would silently lose that sign; refusing to "
                "fit an inconsistent gate."
            )
        return gate, outcome


@dataclass(frozen=True)
class ConditionalUniforms:
    """The uniforms at which a fitted model's draw reproduces observed targets.

    ``quantiles`` and ``sign_uniforms`` have the shape
    :meth:`FittedRegimeGatedQRF.predict_from_uniforms` takes, one array per
    target aligned to the scored rows. ``degenerate`` names the targets whose
    training support was all zero, so no conditional exists and both arrays
    are the caller's placement uniforms; ``ungated`` names the targets fitted
    without a sign gate (one sign in training), whose sign uniform is the
    placement uniform while the quantile is located on the single forest.
    """

    quantiles: dict[str, np.ndarray]
    sign_uniforms: dict[str, np.ndarray]
    degenerate: tuple[str, ...]
    ungated: tuple[str, ...]


def _gate_level_names(model: _TargetModel) -> tuple[str, ...]:
    """``"<column>=<value>"`` for each level a target's gate offsets on its own."""

    levels = getattr(model.gate, "levels", None)
    if levels is None:
        return ()
    return tuple(
        f"{model.columns[position]}={value:g}"
        for position, value in zip(levels.positions, levels.values, strict=True)
    )


#: Thin levels a gate's level report names one by one; past this many (a
#: continuous column declared as a level column) it gives their count.
_GATE_LEVEL_REPORTED_THIN = 50


def _gate_level_report(model: _TargetModel) -> dict[str, object] | None:
    """What a target's level calibration came to, or ``None`` without one.

    ``fit`` is a :class:`GateLevelFit` name; ``levels`` are the supported
    levels, offset under ``offsets`` and tried and dropped under
    ``balance_not_met``; ``reference_levels`` are each column's heaviest level
    and ``thin_levels`` the levels with too few rows of some sign class, which
    share the reference's offsets.
    """

    fit = getattr(model.gate, "level_fit", None)
    if fit is None:
        return None

    def name(position: int, value: float) -> str:
        return f"{model.columns[position]}={value:g}"

    thin = [name(position, value) for position, value in fit.levels.thin]
    return {
        "fit": fit.status,
        "levels": [
            name(position, value)
            for position, value in zip(
                fit.levels.positions, fit.levels.values, strict=True
            )
        ],
        "reference_levels": [
            name(position, value) for position, value in fit.levels.references
        ],
        "thin_levels": (
            thin if len(thin) <= _GATE_LEVEL_REPORTED_THIN else {"count": len(thin)}
        ),
    }


class FittedRegimeGatedQRF:
    """A fitted :class:`RegimeGatedQRF`, ready to draw.

    Holds the per-target gated forests and draws by, for each target in chain
    order: gating each row to a sign class, drawing a magnitude from that
    class's forest at a per-row quantile, and carrying the drawn column forward
    as a predictor for later targets. The draw RNG is seeded from an
    independent ``SeedSequence`` child of the model seed (separate from the
    fit's resampling stream), so a freshly fitted model reproduces its first
    :meth:`predict`, while successive calls on one fitted model advance the
    state and give independent draws.

    Attributes:
        entity: The entity the predictors and targets live on, or ``None`` for
            a model fit on a plain DataFrame (which has no entities).
        predictors: The conditioning columns.
        targets: The drawn columns, in chain order.
        weight_kind: The weight kind this fit *resolved* to
            (:func:`~microcosm.fit.model.resolved_weight_kind`) — ``"design"`` /
            ``"importance"`` / ``"calibrated"`` for a Frame fit (the resolved,
            possibly inherited kind), ``"explicit"`` for a DataFrame fit weighted
            by a caller-supplied column or vector, or ``"none"`` for an
            unweighted fit. Read-only; the value a build records for the
            weights audit (microcosm #300).
    """

    def __init__(
        self,
        *,
        entity: str | None,
        predictors: list[str],
        targets: list[str],
        target_models: dict[str, _TargetModel],
        zero_atol: float,
        draw_seed: np.random.SeedSequence,
        weight_kind: str,
    ) -> None:
        self.entity = entity
        self.predictors = list(predictors)
        self.targets = list(targets)
        self._target_models = target_models
        self._zero_atol = zero_atol
        self._rng = np.random.default_rng(draw_seed)
        self._weight_kind = weight_kind
        # Read now: ``predict(release_models=True)`` drops the target models.
        self._gate_outcomes = {
            name: getattr(model, "gate_outcome", None)
            for name, model in target_models.items()
        }
        self._gate_levels = {
            name: _gate_level_names(model) for name, model in target_models.items()
        }
        self._gate_level_reports = {
            name: report
            for name, model in target_models.items()
            if (report := _gate_level_report(model)) is not None
        }

    @property
    def weight_kind(self) -> str:
        """The weight kind this fit resolved to. See the class docstring."""
        return self._weight_kind

    def regimes(self) -> dict[str, str]:
        """The detected :class:`Regime` label per target."""
        return {name: model.regime for name, model in self._target_models.items()}

    def gate_outcomes(self) -> dict[str, str | None]:
        """The calibration each target's sign gate actually has.

        A :class:`GateOutcome` per gated target and ``None`` for an ungated
        one, so a caller can record where a cross-fitted request kept the
        in-sample gate or fell back to the class rates.
        """
        return dict(self._gate_outcomes)

    def gate_levels(self) -> dict[str, tuple[str, ...]]:
        """The predictor levels each target's gate calibration offsets on its own.

        One ``"<column>=<value>"`` per level that holds offsets of its own
        (``gate_level_columns``), and an empty tuple for a target whose gate
        has none: no level columns, none supported, or the level-free
        calibration kept. Every other level takes the reference.
        """
        return dict(self._gate_levels)

    def gate_level_reports(self) -> dict[str, dict[str, object]]:
        """What each target's level calibration came to, for its receipt.

        One entry per target whose gate was cross-fitted with level columns:
        its :class:`GateLevelFit` (``fit``), the supported levels it offset or
        tried (``levels``), each column's reference level and the levels too
        thin for offsets of their own. :func:`gate_level_settings` gives the
        fixed settings behind them. A target with an in-sample gate, or no
        level columns, has no entry.
        """
        return {name: dict(report) for name, report in self._gate_level_reports.items()}

    def sign_classes(self, target: str) -> tuple[int, ...]:
        """The sign classes of ``target``, ascending.

        The gate's classes for a gated regime, the single sign for an ungated
        one and ``(0,)`` for a degenerate-zero target. Two fitted models read a
        sign uniform the same way only when their class tuples match, so a
        caller that draws one model at uniforms located on another checks them.
        """
        if target not in self._target_models:
            raise ValueError(f"unknown target {target!r}.")
        model = self._target_models[target]
        if model is _RELEASED:
            raise ValueError(f"target {target!r} has been released.")
        if model.gate is not None:
            return tuple(int(value) for value in np.asarray(model.gate.classes_))
        return {
            Regime.POSITIVE_ONLY: (1,),
            Regime.NEGATIVE_ONLY: (-1,),
            Regime.DEGENERATE_ZERO: (0,),
        }[model.regime]

    def predict(
        self,
        frame_or_df: Frame | pd.DataFrame,
        *,
        release_models: bool = False,
    ) -> pd.DataFrame:
        """Draw imputed targets. See
        :meth:`~microcosm.fit.model.FittedModel.predict`.

        Args:
            frame_or_df: Input carrying the predictor columns.
            release_models: Free each target's fitted forests as soon as its
                draws complete. The chain conditions on the DRAWN VALUES, not
                the fitted models, so draws are bit-identical either way; the
                only change is model lifetime. With ``max_samples_leaf=None``
                every forest retains its full leaf-sample store, so a chained
                stage's resident peak drops from the sum of all targets'
                forests to the largest single one. A released model cannot
                predict again — single-pass pipelines (the build stages)
                should pass ``True``; reusable fits keep the default.

        Raises:
            ValueError: If a required predictor column is absent from the input.
        """
        features = self._predictor_frame(frame_or_df)
        out = pd.DataFrame(index=features.index)
        # Accumulate drawn targets so each later target can condition on them
        # (chained-equations imputation), mirroring the fit-time chain order.
        augmented = features.copy()
        for target in self.targets:
            drawn = self._draw_target(augmented, self._target_models[target])
            out[target] = drawn
            augmented[target] = np.asarray(drawn, dtype=np.float64)
            if release_models:
                self._target_models[target] = _RELEASED
        return out

    def predict_from_uniforms(
        self,
        frame_or_df: Frame | pd.DataFrame,
        *,
        quantiles: Mapping[str, np.ndarray],
        sign_uniforms: Mapping[str, np.ndarray],
    ) -> pd.DataFrame:
        """Draw using caller-supplied per-row uniforms, without advancing RNG.

        Each mapping must contain exactly the fitted targets, with one finite
        real numeric one-dimensional array in ``[0, 1)`` per target, aligned
        to input rows. Complex, object and string arrays are refused.
        Supply both arrays even for single-sign or all-zero targets. Later
        targets condition on earlier draws, just as in :meth:`predict`.

        Pairing uniforms with stable entity IDs makes results invariant to
        recipient ordering and batching. Fitted forests remain reusable. The
        legacy :meth:`predict` stream and its consumption order are unchanged.
        """
        features = self._predictor_frame(frame_or_df)
        arrays = {
            name: _validate_uniform_mapping(name, supplied, self.targets, len(features))
            for name, supplied in (
                ("quantiles", quantiles),
                ("sign_uniforms", sign_uniforms),
            )
        }
        out = pd.DataFrame(index=features.index)
        if features.empty:
            return out.reindex(columns=self.targets).astype(np.float64)
        augmented = features.copy()
        for target in self.targets:
            drawn = _draw_target_from_uniforms(
                augmented,
                self._target_models[target],
                arrays["quantiles"][target],
                arrays["sign_uniforms"][target],
            )
            out[target] = drawn
            augmented[target] = drawn
        return out

    def conditional_uniforms(
        self,
        frame_or_df: Frame | pd.DataFrame,
        *,
        sign_placement: Mapping[str, np.ndarray],
        quantile_placement: Mapping[str, np.ndarray],
    ) -> ConditionalUniforms:
        """Locate observed targets on this model's conditional, as uniforms.

        The Rosenblatt transform of each row's observed target vector under
        the fitted conditional: for every target in chain order, with the
        row's predictors and its *observed* earlier targets as features, the
        observed value is placed on the gate's cumulative class probabilities
        (the sign uniform) and, within its sign, on that sign's magnitude
        forest (the quantile; :meth:`_Forest.quantile_positions`). Feeding the
        result to :meth:`predict_from_uniforms` on this model draws each row's
        observed vector back; feeding it to another model fitted with the same
        predictors and targets draws each row at the same standing among its
        peers under that model's conditional, which transports the row from
        one population to another while keeping its relative position.

        Where the observed value gives no position, a class with the gate's
        probability mass or a flat stretch of a forest's conditional, the
        placement inside it is the caller's uniform per row and target
        (``sign_placement`` for the class, ``quantile_placement`` for the
        magnitude), so the result is reproducible and row-order invariant;
        pairing them with stable identities keeps a row's uniforms fixed
        whoever else is scored. Both mappings have the shape
        :meth:`predict_from_uniforms` requires. No model RNG is consumed and
        the fitted forests remain reusable.

        Raises:
            ValueError: If the input lacks a predictor or observed target
                column, carries non-finite targets, or places a row in a sign
                class the fitted gate never saw (the input disagrees with the
                training regime: a nonzero value on a degenerate-zero target,
                a negative value on a target fitted positive-only, and so on).
            RuntimeError: If a target's forests were released.
        """
        features = self._predictor_frame(frame_or_df)
        table = (
            frame_or_df.table(self.entity)
            if isinstance(frame_or_df, Frame)
            else frame_or_df
        )
        missing = [target for target in self.targets if target not in table.columns]
        if missing:
            raise ValueError(
                "conditional_uniforms input is missing observed target column(s) "
                f"{missing}."
            )
        observed = table.loc[:, self.targets].to_numpy(dtype=np.float64)
        if not np.isfinite(observed).all():
            raise ValueError("conditional_uniforms observed targets must be finite.")
        n = len(features)
        signs = _validate_uniform_mapping(
            "sign_placement", sign_placement, self.targets, n
        )
        quants = _validate_uniform_mapping(
            "quantile_placement", quantile_placement, self.targets, n
        )
        quantiles: dict[str, np.ndarray] = {}
        sign_uniforms: dict[str, np.ndarray] = {}
        degenerate: list[str] = []
        ungated: list[str] = []
        top = np.nextafter(1.0, 0.0)
        augmented = features.copy()
        for position, target in enumerate(self.targets):
            model = self._target_models[target]
            if model is _RELEASED:
                raise RuntimeError(
                    "This target's fitted forests were released; refit to locate "
                    "observed values."
                )
            y = observed[:, position]
            labels = np.zeros(n, dtype=int)
            labels[y > self._zero_atol] = 1
            labels[y < -self._zero_atol] = -1
            sign = signs[target]
            quantile = quants[target].copy()
            if model.regime == Regime.DEGENERATE_ZERO:
                if (labels != 0).any():
                    raise ValueError(
                        f"Target {target!r} is degenerate zero in training but the "
                        "input carries nonzero values."
                    )
                degenerate.append(target)
            elif model.regime in (Regime.POSITIVE_ONLY, Regime.NEGATIVE_ONLY):
                expected = 1 if model.regime == Regime.POSITIVE_ONLY else -1
                if (labels != expected).any():
                    raise ValueError(
                        f"Target {target!r} has regime {model.regime!r} in training "
                        "but the input carries values of another sign."
                    )
                forest = model.positive if expected == 1 else model.negative
                quantile = forest.quantile_positions(augmented, y, quantile)
                ungated.append(target)
            else:
                classes = np.asarray(model.gate.classes_)
                index = np.searchsorted(classes, labels)
                index = np.clip(index, 0, len(classes) - 1)
                unknown = sorted(set(labels[classes[index] != labels].tolist()))
                if unknown:
                    raise ValueError(
                        f"Target {target!r}: observed sign class(es) {unknown} are "
                        f"absent from the fitted gate's classes {classes.tolist()}."
                    )
                x = augmented.loc[:, list(model.columns)].to_numpy(dtype=np.float64)
                proba = _gate_proba(model.gate, x)
                rows = np.arange(n)
                mass = proba[rows, index]
                before = np.cumsum(proba, axis=1)[rows, index] - mass
                sign = np.minimum(before + sign * mass, top)
                for code, forest in ((1, model.positive), (-1, model.negative)):
                    mask = labels == code
                    if not mask.any():
                        continue
                    if forest is None:
                        raise ValueError(
                            f"Target {target!r} fitted no forest for sign {code}."
                        )
                    quantile[mask] = forest.quantile_positions(
                        augmented.loc[mask], y[mask], quantile[mask]
                    )
            quantiles[target] = np.asarray(quantile, dtype=np.float64)
            sign_uniforms[target] = np.asarray(sign, dtype=np.float64)
            augmented[target] = y
        return ConditionalUniforms(
            quantiles=quantiles,
            sign_uniforms=sign_uniforms,
            degenerate=tuple(degenerate),
            ungated=tuple(ungated),
        )

    def predict_positive_from_uniforms(
        self,
        frame_or_df: Frame | pd.DataFrame,
        *,
        quantiles: Mapping[str, np.ndarray],
    ) -> pd.DataFrame:
        """Draw every target conditional on it being positive, from caller uniforms.

        The sign gate is bypassed: each row's value is the positive-magnitude
        forest's draw at that row's quantile, i.e. the amount distribution among
        donors that have the target, given the predictors. Use it when a
        separate mechanism decides *who* has the target (a take-up style
        incidence draw) and this model supplies *how much*. ``quantiles`` has
        the shape :meth:`predict_from_uniforms` requires for its ``quantiles``
        argument; no sign uniforms are taken because no sign is drawn. Targets
        whose regime fits no positive forest (negative-only, zero-inflated
        negative, degenerate zero) are refused by name, as are released
        models. Later targets condition on the earlier positive draws. No model
        RNG is consumed.
        """
        features = self._predictor_frame(frame_or_df)
        if not isinstance(quantiles, Mapping) or set(quantiles) != set(self.targets):
            raise ValueError("quantiles must contain exactly the fitted targets.")
        arrays: dict[str, np.ndarray] = {}
        for target in self.targets:
            raw = np.asarray(quantiles[target])
            if raw.dtype.kind not in "iuf":
                raise ValueError(
                    f"quantiles[{target!r}] uniforms must be real numeric arrays."
                )
            values = np.asarray(raw, dtype=np.float64)
            if values.shape != (len(features),):
                raise ValueError(
                    f"quantiles[{target!r}] must have shape ({len(features)},)."
                )
            if not np.isfinite(values).all() or ((values < 0) | (values >= 1)).any():
                raise ValueError(f"quantiles[{target!r}] uniforms must be in [0, 1).")
            arrays[target] = values
        for target in self.targets:
            model = self._target_models[target]
            if model is not _RELEASED and (
                model.regime not in _POSITIVE_FOREST_REGIMES or model.positive is None
            ):
                raise ValueError(
                    f"Target {target!r} has regime {model.regime!r}, which fits no "
                    "positive-magnitude forest; a conditional-on-positive draw is "
                    "undefined."
                )
        out = pd.DataFrame(index=features.index)
        if features.empty:
            return out.reindex(columns=self.targets).astype(np.float64)
        augmented = features.copy()
        for target in self.targets:
            drawn = _draw_positive_from_uniforms(
                augmented, self._target_models[target], arrays[target], target=target
            )
            out[target] = drawn
            augmented[target] = drawn
        return out

    def positive_probability(
        self, frame_or_df: Frame | pd.DataFrame, target: str
    ) -> np.ndarray:
        """The probability that ``target`` is drawn positive, one per input row.

        For a gated target this is the sign gate's probability of the positive
        class at the row's features, the probability
        :meth:`predict_from_uniforms` draws that class with: a row is drawn
        positive where its sign uniform is at or above the gate's probability
        of the classes below it, one minus this value up to rounding. A target
        fitted positive-only has probability one; a negative-only or
        degenerate-zero target, or a gate with no positive class, has zero.

        A caller that must meet a level the donor does not give can shift
        these probabilities and draw against them at its own uniforms. A later
        target in the chain reads the earlier targets' values from the input,
        as :meth:`conditional_uniforms` does. No model RNG is consumed and the
        fitted forests remain reusable.

        Raises:
            ValueError: If ``target`` is not fitted, or the input lacks a
                predictor or an earlier target's column.
            RuntimeError: If the target's forests were released.
        """
        if target not in self._target_models:
            raise ValueError(f"unknown target {target!r}.")
        model = self._target_models[target]
        if model is _RELEASED:
            raise RuntimeError(
                "This target's fitted forests were released; refit to read its gate."
            )
        features = self._predictor_frame(frame_or_df)
        rows = len(features)
        if model.regime == Regime.POSITIVE_ONLY:
            return np.ones(rows, dtype=np.float64)
        if model.gate is None:
            return np.zeros(rows, dtype=np.float64)
        earlier = self.targets[: self.targets.index(target)]
        if earlier:
            table = (
                frame_or_df.table(self.entity)
                if isinstance(frame_or_df, Frame)
                else frame_or_df
            )
            missing = [name for name in earlier if name not in table.columns]
            if missing:
                raise ValueError(
                    f"positive_probability input is missing the earlier chain "
                    f"target column(s) {missing} that {target!r} conditions on."
                )
            for name in earlier:
                features[name] = table[name].to_numpy(dtype=np.float64)
        classes = np.asarray(model.gate.classes_)
        if 1 not in classes:
            return np.zeros(rows, dtype=np.float64)
        x = features.loc[:, list(model.columns)].to_numpy(dtype=np.float64)
        positive = int(np.flatnonzero(classes == 1)[0])
        return np.asarray(_gate_proba(model.gate, x)[:, positive], dtype=np.float64)

    def _predictor_frame(self, frame_or_df: Frame | pd.DataFrame) -> pd.DataFrame:
        """Extract the predictor columns from a Frame or DataFrame input."""
        if isinstance(frame_or_df, Frame):
            if self.entity is None:
                raise ValueError(
                    "This model was fit on a plain DataFrame, so it has no "
                    "entity to read from a Frame. Pass a DataFrame with the "
                    "predictor columns, or fit on a Frame to draw from frames."
                )
            table = frame_or_df.table(self.entity)
        else:
            table = frame_or_df
        missing = [c for c in self.predictors if c not in table.columns]
        if missing:
            kind = "frame" if isinstance(frame_or_df, Frame) else "DataFrame"
            raise ValueError(
                f"predict input ({kind}) is missing predictor column(s) "
                f"{missing}; the model conditions on {self.predictors}."
            )
        return table.loc[:, self.predictors].copy()

    def _draw_target(self, features: pd.DataFrame, model: _TargetModel) -> np.ndarray:
        """Draw one value per row for a single target via its regime pipeline."""
        return _draw_target_with_rng(features, model, self._rng)

    def _gate_draw(
        self,
        gate: HistGradientBoostingClassifier | _CrossFittedGate,
        features: pd.DataFrame,
        columns: tuple[str, ...],
    ) -> np.ndarray:
        """Stochastically assign each row a sign code from the gate's proba.

        Draws the row's sign class from the categorical the gate predicts (not
        the argmax), so the share of rows assigned to each sign reproduces the
        gate's probabilities — that is what preserves the zero mass of a
        zero-inflated target rather than collapsing it to the modal class.

        Args:
            gate: The fitted sign-gate classifier.
            features: The chained predictor frame for this target's rows.
            columns: The exact column order the gate was fit on.

        Returns:
            One sign code (``-1`` / ``0`` / ``1``) per row.
        """
        return _gate_draw_with_rng(gate, features, columns, self._rng)

    def __repr__(self) -> str:
        regimes = ", ".join(f"{k}:{v}" for k, v in self.regimes().items())
        return (
            f"FittedRegimeGatedQRF(entity={self.entity!r}, "
            f"predictors={self.predictors}, regimes[{regimes}])"
        )

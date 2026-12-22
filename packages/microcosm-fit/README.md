# microcosm-fit

The conditional-models operator of the [microcosm](../../DESIGN.md) stack —
imported as `microcosm.fit`. It fits conditional distributions `P(y | x)` over a
`microcosm.frame.Frame` and draws from them.

## Weight-aware by construction

Every fit reads the Frame's typed weights. There is no unweighted default: a
fit that ignores weights cannot be expressed except by passing `weights="none"`
explicitly, and the function says why that is the only escape hatch. `weights`
selects which typed weight vector to use — by default the **design** weights of
the entity that owns the predictors and targets.

This closes the 2026-06 weight-handling failure mode where a silently ignored
weight column reproduced a high-income regime's mass at the wrong scale. Here
the weights are materialized into the fit by **weighted bootstrap**: training
rows are importance-resampled by weight before each forest is grown, so leaf
distributions — and every value drawn from them — reflect the weighted
population, not the unweighted sample.

## The canonical model

`QRF` (alias `RegimeGatedQRF`) is a regime-gated, sequentially-chained
quantile-regression-forest imputer:

- **Regime gates.** Each numeric target's sign support (negative / zero /
  positive) is detected structurally (unweighted) from the training data. A
  zero-inflated target gets a zero-vs-nonzero gate so its zero mass is
  preserved exactly; a sign-mixed target gets a gate per sign so draws never
  interpolate across a zero crossing.
- **Chaining.** Targets are imputed sequentially; each conditions on the
  predictors plus the targets already drawn, so the joint structure across
  targets is preserved.
- **Draws.** A random quantile is sampled per row (seeded) and the forest is
  queried at it, so the draws sample the weighted conditional.

```python
from microcosm.fit import fit

fitted = fit(frame, predictors=["age", "is_male"], targets=["capital_gains"])
draws = fitted.predict(frame)  # one column per target

# Unweighted is opt-in and explicit:
fitted_unweighted = fit(frame, predictors, targets, weights="none")
```

## Dependencies

The heavy dependencies (`scikit-learn`, `quantile-forest`) live here, never in
`microcosm-frame`: an analyst doing imputation installs this shard; an analyst
doing only calibration never pulls them.

`scikit-learn` needs 1.10 or later (`>=1.10`) and has no upper bound; the
workspace lock holds 1.10.0. The sign classifier (the
`HistGradientBoostingClassifier` that decides whether an imputed value is
zero, positive or negative) is fitted with sample weights. 1.10 computes a
weighted fit's bin edges with one call per input column (scikit-learn
PR 34248), where 1.9 made one call per edge and sorted the column each time.
Above 200,000 rows both versions bin a sample of 200,000 rows drawn in
proportion to the weights, so the gain is in fits on 200,000 rows or fewer:
a sign classifier given 207,692 rows and 55 columns fits on the 166,154 it
does not hold out to stop its boosting, and bins them in 0.4 seconds of CPU
time instead of 40, at the same edges (microcosm#2239). On the QRF test
fixtures 1.10.0 imputes the same values as 1.9.1. 1.10 adds up each
histogram's odd-position rows in a separate histogram, so a large weighted
fit's probabilities can move in their last bits, and the sign classifier's
calibration fits (`_fit_gate_calibration`, `_fit_gate_level_calibration`),
which stop at no convergence tolerance, magnify such moves. Fitted on the
real UK donors, the SPI self-employment income sign classifier's
probabilities moved by at most 1.9e-15 (those below 1e-10 by up to 3.9e-6
of their value), which changes a drawn sign only where its uniform falls
between the two probabilities; the APS occupation stage's held-out
calibration slope for skilled trades moved by 1.26e-9 of its value; and the
LCFS TV licence classifier, whose probability a build stores, gave
identical probabilities. 1.10 also rewrote
`LogisticRegression`'s objective, so the multinomial logit in
`microcosm.fit.categorical` gives probabilities that differ in their last
bits: on the test fixtures the drawn categories are the same, and a few
receipt values move by less than 1e-14 of their value. 1.10 deprecates
`LogisticRegression`'s `C`, which `microcosm.fit.categorical` passes; 1.14
removes it. 1.9 bins the classifier's inputs at new edges
(scikit-learn PR 29641), and some tree splits moved, so 1.8 imputes other
values for the same seed (microcosm#1893).

`quantile-forest` needs 1.5 (`>=1.5,<1.6`); the workspace lock holds 1.5.0,
which requires scikit-learn 1.9. 1.5 stores each tree's leaf training rows one
after another instead of in one array padded to the widest leaf, or to
`max_samples_leaf` when one is set (zillow/quantile-forest#201), so a forest's leaf store holds one entry for each
training row a leaf keeps, with no padding. `microcosm.fit.qrf` builds the library's own
`RandomForestQuantileRegressor` and uses only its public interface. Its
`predict` calls pass `interpolation="linear"`: 1.5's default,
`"averaged_inverted_cdf"`, gives other values than the linear interpolation
1.4 used by default (microcosm#1691). A new minor release can change the imputed
values, so moving to one is a method change to review.

The recorded QRF output digests and parity pins hold the values these two
locked versions compute on macOS arm64. A lock change to either library fails
the tests that compare the recorded versions with `uv.lock`, until the digests
and pins are recorded again.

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

`scikit-learn` needs 1.9 or later (`>=1.9`) and has no upper bound; the
workspace lock holds 1.9.1. The recorded QRF output digests and parity pins
hold 1.9.1's values: 1.9 bins the inputs of the sign classifier (the
`HistGradientBoostingClassifier` that decides whether an imputed value is
zero, positive or negative) at new edges (scikit-learn PR 29641), and some
tree splits moved, so 1.8 imputes other values for the same seed
(microcosm#1893). scikit-learn 1.9 needs quantile-forest 1.4.2 or later, the
first release that tracks the sklearn-1.9 tree ABI
(zillow/quantile-forest#152, #153); older `quantile-forest` fails to import
under sklearn 1.9.

`quantile-forest` is pinned exactly (`==1.4.2`). `microcosm.fit.qrf` builds
each forest with a subclass that replaces quantile-forest's private
`BaseForestQuantileRegressor._get_y_train_leaves` with a copy of 1.4.2's that
fills the leaf array in place instead of copying a list of per-tree arrays,
and its `fit` refuses any other installed release. A scikit-learn release
that breaks quantile-forest 1.4.2 therefore needs the pin, the copied method
and `_SUPPORTED_QUANTILE_FOREST_VERSION` moved together.

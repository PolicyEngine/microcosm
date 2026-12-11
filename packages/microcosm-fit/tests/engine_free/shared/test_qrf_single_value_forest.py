"""A forest trained on a single value draws it without being queried.

A gated target fits one forest per sign, on the rows that have it. For a yes/no
target those rows all hold ``1``, so the positive forest's trees have nothing to
split on: each is one leaf of every training row, and quantile-forest would read
all of them, once per tree, for every row it predicts. The draw fills the
quantile grid with the value instead.

That must change no result. These tests compare the filled grid, the draws and
the located quantiles byte for byte with the library's, over the settings that
change how the library reads a leaf (its cap) and how the draw runs (its worker
count). The chain tests compare whole chains, and their random streams, with and
without the shortcut.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from quantile_forest import RandomForestQuantileRegressor

from microcosm.fit import RegimeGatedQRF
from microcosm.fit.qrf import _QUANTILE_GRID, Regime, _fit_forest, _Forest

PREDICT_WORKERS_ENV = "POPULACE_FIT_PREDICT_WORKERS"

#: Enough recipient rows for the draw to run several chunks at several workers.
DONOR_ROWS = 180
RECIPIENT_ROWS = 97
COLUMNS = ("x", "z", "w")
TREES = 5


def _features(rows: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, len(COLUMNS)))


def _recipients(seed: int = 5) -> pd.DataFrame:
    return pd.DataFrame(_features(RECIPIENT_ROWS, seed), columns=list(COLUMNS))


def _forest(y: np.ndarray, *, max_samples_leaf: int | float | None = None) -> _Forest:
    return _fit_forest(
        _features(len(y), seed=1),
        y,
        COLUMNS,
        np.linspace(0.5, 4.0, len(y)),
        seed=3,
        n_estimators=TREES,
        max_samples_leaf=max_samples_leaf,
        rng=np.random.default_rng(4),
    )


def _grid(forest: _Forest, features: np.ndarray) -> np.ndarray:
    """The prediction grid the draw reads, one row per feature row."""
    out = np.full((len(features), len(_QUANTILE_GRID)), np.nan)

    def consume(start: int, stop: int, predictions: np.ndarray) -> None:
        out[start:stop] = predictions

    forest._grid_predictions(features, consume)
    return out


def _library_grid(forest: _Forest, features: np.ndarray) -> np.ndarray:
    """The library's grid, read by linear interpolation as the draw reads it."""
    return np.asarray(
        forest.model.predict(
            features, quantiles=list(_QUANTILE_GRID), interpolation="linear"
        )
    ).reshape(len(features), len(_QUANTILE_GRID))


def _without_shortcut(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every forest go to the library, as before the shortcut."""
    monkeypatch.setattr(_Forest, "_only_training_value", lambda self: None)


def _count_library_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the row count of every library query."""
    rows: list[int] = []
    library_predict = RandomForestQuantileRegressor.predict

    def predict(self, X, *args, **kwargs):  # noqa: N803
        rows.append(len(X))
        return library_predict(self, X, *args, **kwargs)

    monkeypatch.setattr(RandomForestQuantileRegressor, "predict", predict)
    return rows


@pytest.mark.parametrize("workers", ["1", "3"])
@pytest.mark.parametrize("max_samples_leaf", [None, 1, 7, 0.5])
@pytest.mark.parametrize("value", [1.0, -1.0, 0.1, -2500.75, 1e12])
def test_grid_draws_and_positions_equal_the_library(
    value: float,
    max_samples_leaf: int | float | None,
    workers: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every byte the draw reads or returns is the library's."""
    monkeypatch.setenv(PREDICT_WORKERS_ENV, workers)
    forest = _forest(np.full(DONOR_ROWS, value), max_samples_leaf=max_samples_leaf)
    recipients = _recipients()
    features = recipients.to_numpy()
    quantiles = np.random.default_rng(6).random(RECIPIENT_ROWS)
    placement = np.random.default_rng(7).random(RECIPIENT_ROWS)
    # Values on, below and above the one value, so every branch of the location
    # runs.
    located = value + np.resize([0.0, -1.0, 1.0], RECIPIENT_ROWS)

    assert forest._only_training_value() == value
    grid = _grid(forest, features)
    draws = forest.draw(recipients, quantiles)
    positions = forest.quantile_positions(recipients, located, placement)

    assert grid.tobytes() == _library_grid(forest, features).tobytes()
    _without_shortcut(monkeypatch)
    assert draws.dtype == np.float64
    assert draws.tobytes() == forest.draw(recipients, quantiles).tobytes()
    assert (draws == value).all()
    assert (
        positions.tobytes()
        == forest.quantile_positions(recipients, located, placement).tobytes()
    )


def test_single_value_forest_is_never_queried(monkeypatch: pytest.MonkeyPatch) -> None:
    """The slow query does not run, including after a pickle round trip."""
    forest = _forest(np.ones(DONOR_ROWS))
    # Each tree is one leaf of every training row: what makes the query slow.
    leaf_offsets = np.asarray(forest.model.forest_.leaf_offsets)
    assert leaf_offsets.shape == (TREES, 2)
    assert np.diff(leaf_offsets, axis=1).ravel().tolist() == [DONOR_ROWS] * TREES
    queried = _count_library_calls(monkeypatch)
    recipients = _recipients()
    quantiles = np.linspace(0.0, 1.0, RECIPIENT_ROWS)

    for candidate in (forest, pickle.loads(pickle.dumps(forest))):
        assert (candidate.draw(recipients, quantiles) == 1.0).all()

    assert queried == []


@pytest.mark.parametrize("other", [2.0, np.nextafter(1.0, 2.0)])
def test_a_second_value_goes_to_the_library(
    other: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One different training value, however close, keeps the library's path."""
    y = np.ones(DONOR_ROWS)
    y[-40:] = other
    forest = _forest(y)
    assert forest._only_training_value() is None
    queried = _count_library_calls(monkeypatch)
    recipients = _recipients()
    quantiles = np.random.default_rng(8).random(RECIPIENT_ROWS)

    draws = forest.draw(recipients, quantiles)

    assert sum(queried) == RECIPIENT_ROWS
    assert set(np.unique(draws)) <= set(np.unique(forest.model.forest_.y_train)) | set(
        draws[(draws > 1.0) & (draws < other)]
    )
    assert len(np.unique(draws)) > 1


@pytest.mark.parametrize("workers", ["1", "3"])
@pytest.mark.parametrize("fault", ["columns", "infinite", "too_large"])
def test_malformed_input_is_refused_as_the_library_refuses_it(
    fault: str, workers: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library's checks on its input still run, with its own messages."""
    monkeypatch.setenv(PREDICT_WORKERS_ENV, workers)
    forest = _forest(np.ones(DONOR_ROWS))
    features = _features(RECIPIENT_ROWS, seed=9)
    if fault == "columns":
        features = features[:, :-1]
    else:
        features[-1, 0] = np.inf if fault == "infinite" else 1e300

    with pytest.raises(ValueError) as library:
        forest.model.predict(features, quantiles=list(_QUANTILE_GRID))
    with pytest.raises(ValueError) as draw:
        _grid(forest, features)

    assert str(draw.value) == str(library.value)


def test_missing_feature_is_accepted_as_the_library_accepts_it() -> None:
    """The library accepts a missing feature, so the draw does too."""
    forest = _forest(np.ones(DONOR_ROWS))
    features = _features(RECIPIENT_ROWS, seed=10)
    features[0, 0] = np.nan

    assert _grid(forest, features).tobytes() == (
        _library_grid(forest, features).tobytes()
    )


# ----------------------------------------------------------------------------
# Whole chains
# ----------------------------------------------------------------------------


def _chain_donors() -> tuple[pd.DataFrame, list[str]]:
    """Yes/no targets around amounts, so a moved draw would reach later ones."""
    rng = np.random.default_rng(12)
    rows = 600
    x = rng.normal(size=rows)
    z = rng.uniform(0.0, 10.0, rows)
    first_flag = (rng.random(rows) < 1.0 / (1.0 + np.exp(-x))).astype(float)
    amount = np.where(
        rng.random(rows) < 0.6, np.exp(1.0 + 0.5 * x) * (1 + first_flag), 0.0
    )
    common_flag = (rng.random(rows) < 0.95).astype(float)
    # Both signs of one size, so each sign's forest has a single value.
    signed_flag = rng.choice([-2.0, 0.0, 2.0], size=rows, p=[0.2, 0.5, 0.3])
    follower = 3.0 * amount + z + signed_flag
    targets = ["first_flag", "amount", "common_flag", "signed_flag", "follower"]
    columns = [first_flag, amount, common_flag, signed_flag, follower]
    frame = pd.DataFrame({"x": x, "z": z, **dict(zip(targets, columns, strict=True))})
    return frame, targets


def _run_chain() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Fit and draw the chain target by target; return draws and stream states."""
    donors, targets = _chain_donors()
    rng = np.random.default_rng(13)
    recipients = pd.DataFrame(
        {"x": rng.normal(size=230), "z": rng.uniform(0.0, 10.0, 230)}
    )
    model = RegimeGatedQRF(n_estimators=TREES, seed=41)
    state = model.start_chain(donors, ["x", "z"], targets, weights="none")
    draws = pd.DataFrame(index=recipients.index)
    streams: list[str] = []
    regimes: list[str] = []
    for target in targets:
        step = model.fit_draw_next(
            donors, recipients, draws, state=state, weights="none"
        )
        assert step.target == target
        draws[target] = step.raw_draw
        state = step.state
        streams += [state.fit_rng_state_json, state.draw_rng_state_json]
        regimes.append(step.regime)
    return draws, streams, regimes


def test_chain_draws_and_random_streams_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every draw, and both random streams after it, match the library's path."""
    queried = _count_library_calls(monkeypatch)
    draws, streams, regimes = _run_chain()
    with_shortcut = sum(queried)
    queried.clear()
    _without_shortcut(monkeypatch)
    library_draws, library_streams, library_regimes = _run_chain()

    assert regimes == library_regimes
    assert regimes[0] == regimes[2] == Regime.ZERO_INFLATED_POSITIVE
    assert regimes[3] == Regime.THREE_SIGN
    assert streams == library_streams
    for target in draws:
        assert draws[target].to_numpy().tobytes() == (
            library_draws[target].to_numpy().tobytes()
        ), target
    assert set(np.unique(draws["common_flag"])) == {0.0, 1.0}
    assert set(np.unique(draws["signed_flag"])) == {-2.0, 0.0, 2.0}
    # The three flags' rows are the difference: the amounts are still queried.
    flag_rows = int(
        (draws["first_flag"] != 0).sum()
        + (draws["common_flag"] != 0).sum()
        + (draws["signed_flag"] != 0).sum()
    )
    assert 0 < with_shortcut == sum(queried) - flag_rows


def test_monolithic_fit_and_predict_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one-call front door gives the chain's bytes either way."""
    donors, targets = _chain_donors()
    recipients = donors[["x", "z"]].iloc[:150]

    def run() -> pd.DataFrame:
        return (
            RegimeGatedQRF(n_estimators=TREES, seed=43)
            .fit(donors, ["x", "z"], targets, weights="none")
            .predict(recipients)
        )

    with_shortcut = run()
    _without_shortcut(monkeypatch)
    library = run()

    pd.testing.assert_frame_equal(with_shortcut, library, check_exact=True)
    assert with_shortcut.to_numpy().tobytes() == library.to_numpy().tobytes()

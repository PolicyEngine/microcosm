"""The QRF's forests: quantile-forest's own regressor, read by linear interpolation.

``microcosm.fit.qrf._fit_forest`` builds quantile-forest's
``RandomForestQuantileRegressor`` with no subclass. Since quantile-forest 1.5
each tree's leaves list their training rows one after another
(``y_train_indices``), with every leaf's start in ``leaf_offsets``, instead of
sharing one zero-padded array as wide as the longest leaf. quantile-forest
1.5's ``predict`` reads quantiles with ``"averaged_inverted_cdf"`` by default;
the draws pass ``interpolation="linear"``, the definition 1.4 used by default.

These tests pin that the fit builds the library's own class and that a pickled
``_Forest`` loads as it; that each tree stores exactly its bootstrap draws,
without padding; that every grid prediction behind a draw asks for linear
interpolation, which here gives other values than the library's default; that
the draw passes the library the rows sorted by their first four fitted columns,
which changes no draw and no located quantile; and that a missing predictor value
among the rows a forest is grown on is still refused, as quantile-forest 1.4.2
refused it, although 1.5 would fit with it.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from quantile_forest import RandomForestQuantileRegressor

from microcosm.fit import qrf

PREDICTORS = ("first", "second", "third")
#: More columns than the draw's sort key, so that a fifth column tells a key of
#: the first four columns from a key of every column.
SIX_PREDICTORS = ("first", "second", "third", "fourth", "fifth", "sixth")
#: The draw sorts the rows it queries by this many leading fitted columns.
SORT_KEY_COLUMNS = 4
DONOR_ROWS = 600
N_ESTIMATORS = 6
SEED = 13


def _donors(
    columns: tuple[str, ...] = PREDICTORS,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse predictors, so leaves hold several donor rows, and a target."""

    generator = np.random.default_rng(SEED)
    predictors = generator.integers(0, 8, size=(DONOR_ROWS, len(columns)))
    predictors = predictors.astype(np.float64)
    target = np.exp(generator.normal(2.5, 0.6, DONOR_ROWS)) + predictors[:, 0]
    return predictors, target


def _fitted_forest(
    predictors: np.ndarray | None = None,
    *,
    max_samples_leaf: int | None = None,
    columns: tuple[str, ...] = PREDICTORS,
) -> qrf._Forest:
    donor_predictors, target = _donors(columns)
    if predictors is None:
        predictors = donor_predictors
    return qrf._fit_forest(
        predictors,
        target,
        columns,
        None,
        seed=SEED,
        n_estimators=N_ESTIMATORS,
        max_samples_leaf=max_samples_leaf,
        rng=np.random.default_rng(SEED),
    )


def _recipients(columns: tuple[str, ...] = PREDICTORS) -> pd.DataFrame:
    generator = np.random.default_rng(SEED + 1)
    values = generator.integers(0, 8, size=(200, len(columns)))
    return pd.DataFrame(values.astype(np.float64), columns=list(columns))


def _quantiles(rows: int) -> np.ndarray:
    return np.random.default_rng(SEED + 2).random(rows)


def test_the_fit_builds_quantile_forest_s_own_regressor() -> None:
    forest = _fitted_forest()

    assert type(forest.model) is RandomForestQuantileRegressor


def test_a_pickled_forest_loads_as_quantile_forest_s_own_regressor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The type check on loading accepts the library's class, and draws match."""

    forest = _fitted_forest()
    payload = pickle.dumps(forest)
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "3")

    restored = pickle.loads(payload)  # noqa: S301 - written by this test

    assert type(restored.model) is RandomForestQuantileRegressor
    assert restored.columns == forest.columns
    assert restored.model.n_jobs == 3
    recipients = _recipients()
    quantiles = _quantiles(len(recipients))
    assert (
        restored.draw(recipients, quantiles).tobytes()
        == forest.draw(recipients, quantiles).tobytes()
    )


def test_each_tree_stores_its_bootstrap_draws_without_padding() -> None:
    """One stored entry per bootstrap draw, where 1.4 padded every leaf.

    With no leaf cap and no zero weights, every one of a tree's bootstrap draws
    (as many as donor rows) is stored once, in the leaf it reaches.
    """

    store = _fitted_forest().model.forest_
    stored_rows = getattr(store, "y_train_indices", None)

    assert stored_rows is not None, "the forest keeps no unpadded list of leaf rows"
    assert np.asarray(stored_rows).shape == (1, N_ESTIMATORS * DONOR_ROWS)
    assert np.diff(np.asarray(store.tree_offsets)).tolist() == (
        [DONOR_ROWS] * N_ESTIMATORS
    )
    rows_per_node = np.diff(np.asarray(store.leaf_offsets), axis=1)
    assert rows_per_node.sum(axis=1).tolist() == [DONOR_ROWS] * N_ESTIMATORS
    padded_entries = rows_per_node.size * int(rows_per_node.max())
    assert np.asarray(stored_rows).size < padded_entries


def test_the_draw_predicts_the_grid_with_linear_interpolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forest = _fitted_forest()
    library_predict = forest.model.predict
    requested_interpolations: list[object] = []

    def recording_predict(features, *args, **kwargs):
        requested_interpolations.append(kwargs.get("interpolation"))
        return library_predict(features, *args, **kwargs)

    monkeypatch.setattr(forest.model, "predict", recording_predict)
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "1")
    recipients = _recipients()
    quantiles = _quantiles(len(recipients))

    drawn = forest.draw(recipients, quantiles)

    assert requested_interpolations
    assert set(requested_interpolations) == {"linear"}
    grid = list(qrf._QUANTILE_GRID)
    features = recipients.to_numpy()
    linear = np.asarray(
        library_predict(features, quantiles=grid, interpolation="linear")
    )
    expected = qrf._interp_rows(quantiles, qrf._QUANTILE_GRID, linear)
    assert drawn.tobytes() == expected.tobytes()
    library_default = np.asarray(library_predict(features, quantiles=grid))
    assert library_default.tobytes() != linear.tobytes()


@pytest.mark.parametrize(
    "columns", [PREDICTORS, SIX_PREDICTORS], ids=["3-columns", "6-columns"]
)
def test_the_draw_queries_the_library_in_sorted_row_order(
    columns: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library receives the rows sorted by the first four fitted columns.

    The first fitted column is the first sort key and the next three break
    ties, so rows that share their leading values are queried one after
    another; rows equal in all four keep the caller's order. With six columns,
    rows that tie in the first four differ in a later one, so the received
    order tells the four-column key from a key of every column. With three
    columns, every column is a key.
    """
    forest = _fitted_forest(columns=columns)
    library_predict = forest.model.predict
    received_rows: list[np.ndarray] = []

    def recording_predict(features, *args, **kwargs):
        received_rows.append(np.array(features, dtype=np.float64, copy=True))
        return library_predict(features, *args, **kwargs)

    monkeypatch.setattr(forest.model, "predict", recording_predict)
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "1")
    recipients = _recipients(columns)
    features = recipients.to_numpy()
    key = features[:, :SORT_KEY_COLUMNS]
    sorted_rows = features[np.lexsort(key.T[::-1])]
    sorted_by_every_column = features[np.lexsort(features.T[::-1])]

    forest.draw(recipients, _quantiles(len(recipients)))

    assert len(received_rows) > 1
    assert sorted_rows.tobytes() != features.tobytes()
    if len(columns) > SORT_KEY_COLUMNS:
        assert sorted_rows.tobytes() != sorted_by_every_column.tobytes()
    assert np.concatenate(received_rows).tobytes() == sorted_rows.tobytes()


@pytest.mark.parametrize("workers", ["1", "3"])
@pytest.mark.parametrize("max_samples_leaf", [None, 1])
def test_sorted_queries_keep_every_draw_and_position(
    max_samples_leaf: int | None,
    workers: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each row's draw and located quantile are read from its own grid row.

    The expected values read the library's grid predicted for the rows in the
    caller's order, so querying the rows sorted changes no byte. A leaf cap of
    1 takes quantile-forest's NumPy path; no cap takes its compiled one, which
    every larger cap takes too.
    """
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", workers)
    forest = _fitted_forest(max_samples_leaf=max_samples_leaf)
    recipients = _recipients()
    shuffle = np.random.default_rng(SEED + 3).permutation(len(recipients))
    shuffled = recipients.iloc[shuffle]
    quantiles = _quantiles(len(shuffled))
    placement = np.random.default_rng(SEED + 4).random(len(shuffled))
    grid = np.asarray(
        forest.model.predict(
            shuffled.to_numpy(),
            quantiles=list(qrf._QUANTILE_GRID),
            interpolation="linear",
        )
    )

    drawn = forest.draw(shuffled, quantiles)
    located = forest.quantile_positions(shuffled, drawn, placement)

    expected_draws = qrf._interp_rows(quantiles, qrf._QUANTILE_GRID, grid)
    assert drawn.tobytes() == expected_draws.tobytes()
    expected_located = qrf._locate_rows(drawn, placement, qrf._QUANTILE_GRID, grid)
    assert located.tobytes() == expected_located.tobytes()


@pytest.mark.parametrize(
    "fault", ["columns", "no_columns", "one_dimensional", "infinite", "too_large"]
)
def test_the_sorted_query_refuses_rows_as_the_library_refuses_them(
    fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The query refuses the rows the library refuses, with the library's message.

    The library's message for rows that are not a table with columns names
    their shape or values, so those faults use one row: the draw's one chunk
    and the whole table are then the same rows.
    """
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "1")
    forest = _fitted_forest()
    features = _recipients().to_numpy(copy=True)
    if fault == "columns":
        features = features[:, :-1]
    elif fault == "no_columns":
        features = features[:1, :0]
    elif fault == "one_dimensional":
        features = features[:1, 0]
    else:
        features[-1, 0] = np.inf if fault == "infinite" else 1e300

    def ignore(positions: np.ndarray, predictions: np.ndarray) -> None:
        del positions, predictions

    with pytest.raises(ValueError) as library:
        forest.model.predict(
            features, quantiles=list(qrf._QUANTILE_GRID), interpolation="linear"
        )
    with pytest.raises(ValueError) as sorted_query:
        forest._grid_predictions(features, ignore)

    assert str(sorted_query.value) == str(library.value)


def test_a_missing_predictor_value_is_refused_before_the_forest_grows() -> None:
    """quantile-forest 1.4.2 refused a NaN predictor; 1.5 fits with it.

    1.5 sends missing values down one side of each split, and the QRF has no
    rule for missing predictors (callers fit on complete donor rows), so
    ``_fit_forest`` refuses them itself and names the column.
    """

    predictors, _ = _donors()
    predictors[[5, 9, 40], 1] = np.nan

    with pytest.raises(ValueError, match=r"'second' has 3 missing"):
        _fitted_forest(predictors)

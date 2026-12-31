"""A fit or a draw leaves the caller's warning filters as it found them.

``warnings.filters`` is one list for the whole process. Each thread that runs
scikit-learn's or quantile-forest's code saves it, changes it and puts it back,
and threads that overlap can put it back in the wrong order. A build step that
hides a pandas warning while it fits would then lose that setting. Here every
library call ends with the list emptied, as such an overlap can leave it.
scikit-learn warns that "`delayed` should be used with `Parallel`" when it finds
the list empty, so the forest tests print that warning.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from microcosm.fit import CategoricalClassifier
from microcosm.fit import qrf as qrf_module
from test_support.warning_filters import empty_the_warning_filters_after

ROWS = 200


@pytest.fixture
def emptied_after(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """The library calls made, each of which leaves ``warnings.filters`` empty."""
    calls = empty_the_warning_filters_after(
        monkeypatch,
        (qrf_module.RandomForestQuantileRegressor, ("fit", "predict", "apply")),
        (HistGradientBoostingClassifier, ("fit",)),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the caller's own filter")
        yield calls


def _features() -> np.ndarray:
    return np.random.default_rng(0).random((ROWS, 2))


@pytest.mark.parametrize("workers", ["1", "4"])
@pytest.mark.parametrize("values", ["varied", "single"])
def test_a_forest_s_fit_and_draw_keep_the_callers_filters(
    monkeypatch: pytest.MonkeyPatch, emptied_after: list[str], workers: str, values: str
) -> None:
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", workers)
    features = _features()
    target = features[:, 0] if values == "varied" else np.ones(ROWS)
    filters = list(warnings.filters)

    forest = qrf_module._fit_forest(
        features,
        target,
        ("x", "z"),
        None,
        seed=0,
        n_estimators=4,
        max_samples_leaf=None,
        rng=np.random.default_rng(0),
    )
    after_the_fit = list(warnings.filters)
    assert "fit" in emptied_after
    emptied_after.clear()
    forest.draw(pd.DataFrame(features, columns=["x", "z"]), np.full(ROWS, 0.5))

    assert after_the_fit == filters
    assert list(warnings.filters) == filters
    assert ("predict" if values == "varied" else "apply") in emptied_after


@pytest.mark.parametrize("rows", [ROWS, 4], ids=["held_out_rows", "no_held_out_rows"])
def test_a_sign_gate_s_fit_keeps_the_callers_filters(
    emptied_after: list[str], rows: int
) -> None:
    features = _features()[:rows]
    labels = np.arange(rows) % 2
    filters = list(warnings.filters)

    qrf_module._fit_gate_classifier(0, features, labels, None)

    assert list(warnings.filters) == filters
    assert emptied_after


def test_a_category_model_s_fit_keeps_the_callers_filters(
    emptied_after: list[str],
) -> None:
    table = pd.DataFrame(_features(), columns=["x", "z"])
    table["label"] = np.where(table["x"] > 0.5, "a", "b")
    filters = list(warnings.filters)

    CategoricalClassifier(boosted_weight=1.0).fit(
        table, ["x", "z"], ["label"], weights="none"
    )

    assert list(warnings.filters) == filters
    assert emptied_after

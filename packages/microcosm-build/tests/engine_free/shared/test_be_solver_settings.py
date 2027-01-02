"""Belgium's shipped solver settings keep household weights close together.

At a learning rate of 0.15 the 18 population counts never settle. Each late step
overshoots and swings back, and the weights drift apart while the fit stays
about the same. The largest household ends at its cap and the median sinks, so
the ratio of the two can pass BE-MC6's limit of 5.

These tests solve a small made-up problem of the same shape with the settings in
``be/calibration_settings.json``. No donor data is used.
"""

import json
from importlib import resources

import numpy as np
import pandas as pd
import pytest

from microcosm.calibrate import Target, TargetSet, calibrate
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

REGIONS = ("BE1", "BE2", "BE3")
#: Men and women aged 0 to 17, 18 to 64 and 65 or over, by region: Statbel,
#: population on 1 January 2025. These are the 18 counts the build fits.
COUNTS = np.array(
    [
        [137223, 409193, 68929, 131517, 412811, 96122],
        [673449, 2042553, 683817, 642319, 2014794, 807834],
        [376599, 1111407, 326852, 359663, 1108708, 421761],
    ],
    dtype=float,
)
SOURCES = 3_000


def _settings():
    path = resources.files("microcosm.build.be") / "calibration_settings.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _households(seed):
    """Two copies of each made-up household, each copy placed in some region.

    Columns count men and women in the three age bands. Like the donor, the
    households hold too many children and too few people over 64, and come in
    many different shapes. With only a few shapes the weights have little room
    to drift, and the old learning rate would look better than it is.
    """
    rng = np.random.default_rng(seed)
    adults = np.array(
        [
            [0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
        ]
    )
    people = adults[rng.choice(6, SOURCES, p=[0.14, 0.18, 0.05, 0.09, 0.42, 0.12])]
    working_age = people[:, 1] + people[:, 4] > 0
    with_children = working_age & (rng.random(SOURCES) < 0.45)
    larger = working_age & (rng.random(SOURCES) < 0.15)
    for column, share, mean in (
        (0, with_children, 0.95),
        (3, with_children, 0.9),
        (1, larger, 0.65),
        (4, larger, 0.65),
        (2, larger, 0.1),
        (5, larger, 0.2),
    ):
        people[:, column] += np.where(share, rng.poisson(mean, SOURCES), 0)
    source = np.repeat(np.arange(SOURCES), 2)
    region = rng.choice(3, len(source), p=COUNTS.sum(axis=1) / COUNTS.sum())
    return source, region, people[source]


def _solve(seed, **overrides):
    settings = _settings() | overrides
    source, region, people = _households(seed)
    table = pd.DataFrame(
        {
            "household_id": np.arange(1, len(source) + 1),
            "household_all_id": np.zeros(len(source), dtype=np.int64),
        }
    )
    targets = []
    for i, name in enumerate(REGIONS):
        for j in range(6):
            column = f"{name.lower()}_{j}"
            table[column] = np.where(region == i, people[:, j], 0).astype(float)
            targets.append(
                Target(
                    name=column,
                    entity="household",
                    measure=column,
                    value=COUNTS[i, j],
                    source="Made-up test problem",
                )
            )
    start = np.full(len(source), COUNTS.sum() / people.sum())
    frame = Frame(
        {"household": table, "all": pd.DataFrame({"all_id": [0]})},
        EntitySchema(person_entity="household", group_entities=("all",)),
        {"household": Weights(start, WeightKind.DESIGN)},
    )
    result = calibrate(
        frame,
        TargetSet(targets),
        weight_entity="household",
        method="adam",
        epochs=settings["epochs"],
        learning_rate=settings["learning_rate"],
        mass=settings["mass"],
        max_weight_ratio=settings["max_weight_ratio"],
        seed=0,
    )
    weights = np.asarray(result.frame.weights_for("household").values)
    columns = [target.name for target in targets]
    misses = weights @ table[columns].to_numpy() / COUNTS.ravel() - 1
    households = np.bincount(source, weights)
    return {
        "ratio": households.max() / np.median(households),
        "median_over_start": np.median(households) / (2 * start[0]),
        "worst_miss": np.abs(misses).max(),
    }


@pytest.mark.parametrize("seed", [1, 2])
def test_shipped_settings_keep_weights_together_and_fit_the_counts(seed):
    solved = _solve(seed)
    assert solved["ratio"] < 3
    assert solved["median_over_start"] > 0.95
    assert solved["worst_miss"] < 0.01


@pytest.mark.parametrize("seed", [1, 2])
def test_the_old_learning_rate_fails_the_same_check(seed):
    """The problem above can show the fault it guards against."""
    solved = _solve(seed, learning_rate=0.15)
    assert solved["ratio"] > 3
    assert solved["median_over_start"] < 0.95


def test_learning_rate_and_epochs_do_not_grow_drift():
    """Drift grows roughly with the learning rate squared times the epochs."""
    settings = _settings()
    assert settings["learning_rate"] ** 2 * settings["epochs"] <= 1.2 + 1e-9


def test_one_step_is_no_larger_than_the_population_tolerance():
    path = resources.files("microcosm.build.be") / "checks.json"
    text = json.loads(path.read_text(encoding="utf-8"))
    checks = []

    def walk(value):
        if isinstance(value, dict):
            if value.get("id") == "demographics_vs_statbel":
                checks.append(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(text)
    (check,) = checks
    assert _settings()["learning_rate"] <= check["parameters"]["default_rtol"]

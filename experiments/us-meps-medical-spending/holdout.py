"""Hold MEPS sampling units out of the donor pool and predict their spending.

Each of five folds holds out a fifth of HC-256's primary sampling units (PSUs).
The stage's cells, built on the other four fifths, predict the held-out
respondents, whose own spending is known. Two measures, per method:

- ``mean``: predicted over actual weighted spending (1 is unbiased);
- ``crps``: the continuous ranked probability score of the donor distribution,
  a proper score, as a ratio to cells of coverage, age band and sex alone
  (below 1 is better).

Standard errors linearize each ratio over HC-256's variance strata and PSUs, and
take the predictions as given. No group rests on fewer respondents than AHRQ asks
of a published MEPS estimate. Run from the repository root:

    uv run python experiments/us-meps-medical-spending/holdout.py --out DIR
    uv run python experiments/us-meps-medical-spending/holdout.py --forest --out DIR
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from microcosm.build.us_runtime.meps_medical_spending import (
    AGE_GROUPS,
    CELL_LADDER,
    MEPS_HC_2024,
    MINIMUM_DONORS,
    MINIMUM_REPORTED_RESPONDENTS,
    PREDICTORS,
    SPENDING_COLUMNS,
    TOTAL_COLUMN,
    donor_cells,
    expected_medical_spending,
    fetch_meps_public_file,
    load_meps_medical_spending_donors,
    medicaid_eligibility_group,
)

FOLDS = 5
MEDICAID = "meps_medicaid_paid_medical_spending"
REFERENCE = "coverage, age band, sex"
STAGE = "stage: coverage, age band, disability, SSI, health"
LADDERS: dict[str, tuple[tuple[str, ...], ...]] = {
    REFERENCE: (
        ("coverage", "age_band", "sex"),
        ("coverage", "age_third"),
        ("coverage",),
    ),
    "coverage, age band, disability, SSI": (
        ("coverage", "age_band", "disabled", "ssi"),
        ("coverage", "age_third", "disabled", "ssi"),
        ("coverage", "age_third"),
        ("coverage",),
    ),
    STAGE: CELL_LADDER,
    "stage, age kept one rung longer": (
        CELL_LADDER[0],
        ("coverage", "age_band", "poor_health"),
        ("coverage", "age_band"),
        *CELL_LADDER[1:],
    ),
}
#: Agreement assumed between CPS and MEPS reports of out-of-pocket spending: the
#: correlation of their ranks on a normal scale.
OUT_OF_POCKET_AGREEMENT = (1.0, 0.7, 0.4)


def crps(values: np.ndarray, weights: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Score one weighted donor distribution against each actual value."""

    order = np.argsort(values, kind="stable")
    x, p = values[order], weights[order] / weights.sum()
    below = np.cumsum(p)
    first_moment = np.cumsum(p * x)
    position = np.searchsorted(x, actual, side="right")
    mass = np.r_[0.0, below][position]
    moment = np.r_[0.0, first_moment][position]
    distance = actual * (2 * mass - 1) + first_moment[-1] - 2 * moment
    spread = (np.diff(x) * below[:-1] * (1 - below[:-1])).sum()
    return distance - spread


def predict_cells(
    recipients: pd.DataFrame, donors: pd.DataFrame, ladder: tuple[tuple[str, ...], ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each recipient's predicted mean and CRPS by column, and donors."""

    amounts = donors[list(SPENDING_COLUMNS)].to_numpy(float)
    actual = recipients[list(SPENDING_COLUMNS)].to_numpy(float)
    weight = donors.weight.to_numpy(float)
    mean, score = np.empty_like(actual), np.empty_like(actual)
    count = np.empty(len(recipients))
    for cells in donor_cells(recipients, donors, ladder=ladder):
        for cell in np.unique(cells.cell):
            rows = cells.recipients[cells.cell == cell]
            pool = cells.donors[cells.start[cell] : cells.stop[cell]]
            count[rows] = len(pool)
            mean[rows] = np.average(amounts[pool], axis=0, weights=weight[pool])
            for j in range(amounts.shape[1]):
                score[rows, j] = crps(amounts[pool, j], weight[pool], actual[rows, j])
    return mean, score, count


def predict_forest(
    recipients: pd.DataFrame, donors: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict with the repository's forest neighbourhoods, within coverage."""

    from microcosm.fit.donors import forest_neighbourhoods

    features = ["age", "sex", "disabled", "ssi", "poor_health"]
    amounts = donors[list(SPENDING_COLUMNS)].to_numpy(float)
    actual = recipients[list(SPENDING_COLUMNS)].to_numpy(float)
    mean, score = np.empty_like(actual), np.empty_like(actual)
    count = np.empty(len(recipients))
    for coverage in np.unique(recipients.coverage):
        pool = np.flatnonzero(donors.coverage == coverage)
        rows = np.flatnonzero(recipients.coverage == coverage)
        neighbours = forest_neighbourhoods(
            donors[features].to_numpy(float)[pool],
            np.log1p(amounts[pool]),
            recipients[features].to_numpy(float)[rows],
            donor_weights=donors.weight.to_numpy(float)[pool],
            n_estimators=100,
            seed=0,
        ).tocsr()
        for k, row in enumerate(rows):
            near = slice(neighbours.indptr[k], neighbours.indptr[k + 1])
            value = amounts[pool[neighbours.indices[near]]]
            share = neighbours.data[near]
            count[row] = len(share)
            mean[row] = np.average(value, axis=0, weights=share)
            for j in range(amounts.shape[1]):
                score[row, j] = crps(value[:, j], share, actual[row, j : j + 1])[0]
    return mean, score, count


def out_of_pocket_third(
    people: pd.DataFrame, donors: pd.DataFrame, agreement: float, seed: int
) -> np.ndarray:
    """Place each person's out-of-pocket report in a third of the donors' spending.

    The thirds come from ``donors`` alone, within coverage and age. ``agreement``
    1 treats the report as the MEPS amount itself; below 1, noise moves the
    person's rank. Ties, mostly at zero, are broken at random.
    """

    column = "meps_out_of_pocket_medical_spending"
    rng = np.random.default_rng(seed)
    rank = np.full(len(people), 0.5)
    ranked = donors.groupby(["coverage", "age_third"])
    for cell, rows in people.groupby(["coverage", "age_third"]).indices.items():
        if cell not in ranked.groups:
            continue
        pool = donors.loc[ranked.groups[cell]].sort_values(column)
        below = np.r_[0.0, np.cumsum(pool.weight) / pool.weight.sum()]
        amount = people[column].to_numpy(float)[rows]
        low, high = (
            below[np.searchsorted(pool[column], amount, side=side)]
            for side in ("left", "right")
        )
        rank[rows] = low + rng.random(len(rows)) * (high - low)
    noise = rng.standard_normal(len(people)) * np.sqrt(1 - agreement**2)
    rank = norm.cdf(agreement * norm.ppf(rank.clip(1e-9, 1 - 1e-9)) + noise)
    return np.minimum((rank * 3).astype(int), 2)


def standard_error(weighted: np.ndarray, donors: pd.DataFrame) -> float:
    """Stratified standard error of a weighted total over HC-256's PSUs."""

    units = pd.Series(weighted).groupby(donors.psu.to_numpy()).sum()
    strata = units.groupby(units.index // 10)
    return float(np.sqrt((strata.var(ddof=1) * strata.size()).sum()))


def ratio_and_error(
    numerator: np.ndarray, denominator: np.ndarray, donors: pd.DataFrame
) -> list[float]:
    """Return a ratio of weighted totals and its stratified standard error."""

    weight = donors.weight.to_numpy(float)
    bottom = (denominator * weight).sum()
    ratio = (numerator * weight).sum() / bottom
    influence = (numerator - ratio * denominator) * weight / bottom
    return [round(float(ratio), 4), round(standard_error(influence, donors), 4)]


def ratios_when_matched_to_themselves(donors: pd.DataFrame) -> dict[str, float]:
    """Predicted over actual totals with every donor also a recipient."""

    columns = list(SPENDING_COLUMNS)
    predicted = expected_medical_spending(donors, donors).mul(donors.weight, axis=0)
    actual = donors[columns].mul(donors.weight, axis=0)
    return (predicted.sum() / actual.sum()).round(4).to_dict()


def groups_of(donors: pd.DataFrame) -> dict[str, tuple[pd.Series, str]]:
    everyone = pd.Series(True, index=donors.index)
    medicaid = donors.coverage.between(4, 7)
    return {
        **{column: (everyone, column) for column in SPENDING_COLUMNS},
        "total, fair or poor health": (donors.poor_health.eq(1), TOTAL_COLUMN),
        "total, disabled": (donors.disabled.eq(1), TOTAL_COLUMN),
        "total, SSI": (donors.ssi.eq(1), TOTAL_COLUMN),
        "total, 85 and over": (donors.age.ge(85), TOTAL_COLUMN),
        "total, TRICARE, CHAMPVA or VA": (donors.coverage.eq(8), TOTAL_COLUMN),
        "total, other public program": (donors.coverage.eq(16), TOTAL_COLUMN),
        "total, no coverage": (donors.coverage.eq(0), TOTAL_COLUMN),
        "Medicaid, enrolled under 19": (medicaid & donors.age.lt(19), MEDICAID),
        "Medicaid, enrolled 19-64": (medicaid & donors.age.between(19, 64), MEDICAID),
        "Medicaid, enrolled 65 and over": (medicaid & donors.age.ge(65), MEDICAID),
    }


def relative_standard_errors(donors: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Each MEPS total's standard error over the total itself.

    AHRQ asks for a warning from 0.3 and no estimate above 0.5. Cells resting on
    too few respondents are left out.
    """

    labels = np.array([label for label, _start in AGE_GROUPS])
    band = labels[np.digitize(donors.age, [start for _, start in AGE_GROUPS[1:]])]
    eligibility = medicaid_eligibility_group(donors, donors.age).to_numpy()
    tables = {column: (column, band) for column in SPENDING_COLUMNS}
    tables["Medicaid by eligibility group"] = (MEDICAID, eligibility)
    errors: dict[str, dict[str, float]] = {name: {} for name in tables}
    for name, (column, group) in tables.items():
        for label in np.unique(group):
            amount = donors[column].to_numpy(float) * (group == label)
            if (amount > 0).sum() >= MINIMUM_REPORTED_RESPONDENTS:
                weighted = amount * donors.weight.to_numpy(float)
                error = standard_error(weighted, donors) / weighted.sum()
                errors[name][str(label)] = round(error, 4)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meps-source", type=Path)
    parser.add_argument("--forest", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    path = fetch_meps_public_file(source=args.meps_source)
    donors = load_meps_medical_spending_donors(path)
    psu = pd.factorize(donors.psu)[0]
    units = psu.max() + 1
    rng = np.random.default_rng(20270101)
    fold = (rng.permutation(units) % FOLDS)[psu]

    methods: dict[str, Callable] = {
        name: lambda r, d, ladder=ladder: predict_cells(r, d, ladder)
        for name, ladder in LADDERS.items()
    }
    if args.forest:
        methods = {
            REFERENCE: methods[REFERENCE],
            "forest, age as years": predict_forest,
        }
    else:
        for rho in OUT_OF_POCKET_AGREEMENT:

            def with_reports(r, d, rho=rho):
                return predict_cells(
                    r.assign(oop=out_of_pocket_third(r, d, rho, seed=1)),
                    d.assign(oop=out_of_pocket_third(d, d, 1.0, seed=0)),
                    ((*CELL_LADDER[0], "oop"), *CELL_LADDER),
                )

            methods[f"stage + out-of-pocket third, agreement {rho}"] = with_reports

    results = {}
    for name, method in methods.items():
        mean = np.empty((len(donors), len(SPENDING_COLUMNS)))
        score, count = np.empty_like(mean), np.empty(len(donors))
        for k in range(FOLDS):
            held = np.flatnonzero(fold == k)
            mean[held], score[held], count[held] = method(
                donors.iloc[held], donors.iloc[np.flatnonzero(fold != k)]
            )
        results[name] = mean, score, count

    actual = donors[list(SPENDING_COLUMNS)].to_numpy(float)
    table = {}
    for name, (mean, score, count) in results.items():
        means = {}
        for label, (rows, column) in groups_of(donors).items():
            j = SPENDING_COLUMNS.index(column)
            keep = rows.to_numpy(float)
            behind = int(((actual[:, j] > 0) & rows.to_numpy()).sum())
            if behind < MINIMUM_REPORTED_RESPONDENTS:
                raise ValueError(f"{label} rests on {behind} respondents.")
            means[label] = ratio_and_error(
                mean[:, j] * keep, actual[:, j] * keep, donors
            )
        reference = results[REFERENCE][1]
        table[name] = {
            "median_donors": float(np.median(count)),
            "mean": means,
            "crps": {
                column: ratio_and_error(score[:, j], reference[:, j], donors)
                for j, column in enumerate(SPENDING_COLUMNS)
            },
        }
    receipt = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "microcosm_commit": subprocess.run(
            ["git", "describe", "--always", "--abbrev=40", "--dirty", "--exclude=*"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "donor_file": MEPS_HC_2024.name,
        "donor_member_sha256": MEPS_HC_2024.member_sha256,
        "respondents": len(donors),
        "sampling_units": int(units),
        "folds": FOLDS,
        "variance_strata": int((donors.psu // 10).nunique()),
        "minimum_donors": MINIMUM_DONORS,
        "minimum_reported_respondents": MINIMUM_REPORTED_RESPONDENTS,
        "stage_predictors": list(PREDICTORS),
        "matched_to_themselves": ratios_when_matched_to_themselves(donors),
        "meps_relative_standard_errors": relative_standard_errors(donors),
        "values": "[ratio, standard error]",
        "methods": table,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / ("holdout-forest.json" if args.forest else "holdout.json")
    target.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    shown = pd.DataFrame(
        {
            name: {
                **{f"mean {k}": v[0] for k, v in entry["mean"].items()},
                **{f"crps {k}": v[0] for k, v in entry["crps"].items()},
            }
            for name, entry in table.items()
        }
    )
    print(shown.to_string())


if __name__ == "__main__":
    main()

"""Total Belgium's donor money by donor half, with the #2105 check.

``frame_report`` takes a built Belgian frame. For each money column it gives the
weighted total, positive and negative parts, and people with an amount, split by
``donor_support_stratum``. For person columns it gives the same amounts for
children and for likely dependents. Report-only: it binds nothing, reads no
Belgian total and writes no file. It has no command yet.
"""

from __future__ import annotations

import numpy as np

STRATUM = "donor_support_stratum"
PAY = "employment_income"
PEOPLE_LABEL = (
    "The US donor puts some tax-return income on children and likely dependents "
    "(microcosm#2105)."
)
RENTAL_LABEL = (
    "US rental income in this donor is about three times its official total. Don't use."
)
GAINS_LABEL = (
    "The US donor's extreme-gains records start at ordinary weights here, so this "
    "total means nothing. Don't use."
)
PAY_LABEL = (
    "Euros of 2025, mapped from RSZ's daily-wage classes after calibration. Not "
    "converted at the rate, and not exported."
)
DEPENDENT_BASIS = (
    "The donor carries no dependent flag. Likely dependents are people with a "
    "parent in the household who are under 19, or under 24 and in full-time "
    "education."
)


def _amounts(values, weights):
    total = values * weights
    return {
        "total": float(total.sum()),
        "positive": float(total[values > 0].sum()),
        "negative": float(total[values < 0].sum()),
        "weighted_count_nonzero": float(weights[values != 0].sum()),
    }


def money_report(person, household, weights, columns):
    """Totals by donor half, and who holds them.

    ``weights`` are the household weights, in ``household`` order; a person has
    their household's weight.
    """
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(household):
        raise ValueError("Household weights must match the household table.")
    index = household.set_index("household_id")
    if not index.index.is_unique or index[STRATUM].isna().any():
        raise ValueError("Each household needs one id and one donor stratum.")
    place = index.index.get_indexer(person["person_household_id"])
    if (place < 0).any():
        raise ValueError("Every person must belong to a household.")
    strata = {
        "household": index[STRATUM].to_numpy(dtype=object),
        "person": index[STRATUM].to_numpy(dtype=object)[place],
    }
    tables = {"household": household, "person": person}
    unit_weights = {"household": weights, "person": weights[place]}
    age = person["age"].to_numpy()
    parent = person[["parent_1_person_id", "parent_2_person_id"]].notna().any(axis=1)
    student = person["enrolled_full_time"].fillna(False).to_numpy(dtype=bool)
    held_by = {
        "under_18": age < 18,
        "likely_dependents": parent.to_numpy() & ((age < 19) | ((age < 24) & student)),
    }
    halves = sorted(set(strata["household"]))
    # A copied household keeps its survey original's source_household_id.
    copies = household.groupby("source_household_id")[STRATUM].nunique()
    result = {}
    for entity, names in columns.items():
        for name in names:
            values = tables[entity][name].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{entity}.{name} holds a missing amount.")
            weight = unit_weights[entity]
            row = {
                "all": _amounts(values, weight),
                "by_donor_stratum": {
                    half: _amounts(
                        values[strata[entity] == half], weight[strata[entity] == half]
                    )
                    for half in halves
                },
            }
            if entity == "person":
                row["held_by"] = {
                    group: {
                        half: _amounts(
                            values[mask & (strata["person"] == half)],
                            weight[mask & (strata["person"] == half)],
                        )
                        for half in halves
                    }
                    for group, mask in held_by.items()
                }
            if name == "rental_income":
                row["label"] = RENTAL_LABEL
            if name == "realized_capital_gains":
                row["label"] = GAINS_LABEL
            if name == PAY:
                row["label"] = PAY_LABEL
            result[f"{entity}.{name}"] = row
    return {
        "schema_version": 1,
        "label": PEOPLE_LABEL,
        "dependent_basis": DEPENDENT_BASIS,
        "households_by_donor_stratum": {
            half: float(weights[strata["household"] == half].sum()) for half in halves
        },
        "source_households": len(copies),
        "source_households_in_every_stratum": int((copies == len(halves)).sum()),
        "columns": result,
    }


def frame_report(frame, columns):
    """The report on a built frame: every declared money column, and pay."""
    return money_report(
        frame.table("person"),
        frame.table("household"),
        frame.weights_for("household").values,
        {**columns, "person": [PAY, *columns["person"]]},
    )

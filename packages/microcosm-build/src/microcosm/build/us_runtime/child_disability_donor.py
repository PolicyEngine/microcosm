"""Transfer the December SIPP child difficulty count by exact age and sex.

The count is sufficient for both SSI cutoffs. Sampling its survey-weighted
distribution is equivalent to drawing a whole battery and summing the answers.
The donor pool includes children with no difficulties.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.sipp_december_person_rows import SippDecemberPersonRows
from microcosm.frame import Frame

__all__ = [
    "SIPP_CHILD_DISABILITY_READ_PARAMETERS",
    "SIPP_CHILD_DISABILITY_SOURCE_COLUMNS",
    "build_sipp_2023_child_disability_donor",
    "child_ssi_medical_severity_scores",
]

# Census 2023 SIPP User's Guide §4.3.4 and data dictionary, restricted to
# children through age 14. The battery is unobserved below age one.
_ITEM_AGES = {
    "EHEARING": (1, 14),
    "ESEEING": (1, 14),
    "ECOGNIT": (5, 14),
    "EAMBULAT": (5, 14),
    "ESELFCARE": (5, 14),
    "EDDELAY": (1, 4),
    "EPLAYDIF": (5, 14),
    "ESCHOOLWK": (5, 14),
}
SIPP_CHILD_DISABILITY_SOURCE_COLUMNS = (
    "SSUID",
    "MONTHCODE",
    "WPFINWGT",
    "TAGE",
    "ESEX",
    "THHLDSTATUS",
    *_ITEM_AGES,
)
SIPP_CHILD_DISABILITY_READ_PARAMETERS: dict[str, object] = {
    "table": "sipp_person",
    "delimiter": "|",
    "month_column": "MONTHCODE",
    "month": 12,
    "source_columns": list(SIPP_CHILD_DISABILITY_SOURCE_COLUMNS),
}


def build_sipp_2023_child_disability_donor(
    rows: SippDecemberPersonRows,
) -> pd.DataFrame:
    """Select only the battery and its universe from the shared December read."""

    return rows.source_table(SIPP_CHILD_DISABILITY_SOURCE_COLUMNS)


def _ages(values: pd.Series) -> np.ndarray:
    age = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(age) & (age >= 0) & (age == np.floor(age))).all():
        raise ValueError("Child disability requires finite nonnegative integer ages.")
    return age


def _battery_distributions(donor: pd.DataFrame) -> dict[tuple[int, bool], np.ndarray]:
    """Return the cumulative weight share at each count, starting at zero."""

    missing = sorted(set(SIPP_CHILD_DISABILITY_SOURCE_COLUMNS) - set(donor))
    if missing:
        raise ValueError(f"SIPP child disability missing column(s): {missing}.")
    if not donor["THHLDSTATUS"].isin(range(1, 7)).all():
        raise ValueError("SIPP child disability requires THHLDSTATUS from 1 to 6.")
    if not donor["MONTHCODE"].isin([12]).all():
        raise ValueError("SIPP child disability requires December rows.")

    # Only current household members need an age to identify the child sample.
    # Movers and inactive people can lack demographics. Neither they nor
    # infants supply any answers, even to the hearing and vision questions.
    resident = donor["THHLDSTATUS"].isin([1, 2])
    age = pd.Series(np.nan, index=donor.index)
    age.loc[resident] = _ages(donor.loc[resident, "TAGE"])
    excluded = donor.loc[~resident | age.eq(0)]
    for item in _ITEM_AGES:
        if excluded[item].notna().any():
            raise ValueError(f"SIPP {item} must be blank out of universe.")

    child = age.between(1, 14)
    donor = donor.loc[child]
    age = age.loc[child]
    if not donor["ESEX"].isin([1, 2]).all():
        raise ValueError("SIPP child disability sex (ESEX) must be 1 or 2.")
    weight = pd.to_numeric(donor["WPFINWGT"], errors="coerce")
    if weight.isna().any() or not (np.isfinite(weight) & (weight >= 0)).all():
        raise ValueError(
            "SIPP child disability weights must be finite and nonnegative."
        )

    count = np.zeros(len(donor), dtype=np.int64)
    for item, (first, last) in _ITEM_AGES.items():
        asked = age.between(first, last)
        values = donor[item]
        if (asked & ~values.isin([1, 2])).any() or (~asked & values.notna()).any():
            raise ValueError(
                f"SIPP {item} must be 1 or 2 when asked and blank out of universe."
            )
        count += values.eq(1).to_numpy(dtype=bool, na_value=False)

    cells = pd.DataFrame(
        {"age": age, "female": donor["ESEX"].eq(2), "count": count, "weight": weight}
    )
    distributions = {}
    for key, cell in cells.loc[weight.gt(0)].groupby(["age", "female"]):
        # Canonical summation order keeps draws stable under donor permutation.
        cell = cell.sort_values(["count", "weight"])
        mass = np.bincount(cell["count"], weights=cell["weight"])
        cumulative = mass.cumsum()
        if not np.isfinite(cumulative[-1]):
            raise ValueError(f"Nonfinite SIPP child donor weight at age/sex {key}.")
        distributions[key] = cumulative / cumulative[-1]
    return distributions


def _female(person: pd.DataFrame, child: np.ndarray) -> np.ndarray:
    for column, codes, female in (
        ("is_female", (0, 1), 1),
        ("is_male", (0, 1), 0),
        ("A_SEX", (1, 2), 2),
    ):
        if column in person:
            values = person.loc[child, column]
            if not values.isin(codes).all():
                raise ValueError(f"Invalid child disability sex in {column}.")
            return values.eq(female).to_numpy(dtype=bool)
    raise ValueError("Child disability requires is_female, is_male, or A_SEX.")


def child_ssi_medical_severity_scores(
    frame: Frame, sipp_donor: pd.DataFrame, *, seed: int
) -> np.ndarray:
    """Return difficulty count plus a seeded fraction, zero at ages 15+."""

    distributions = _battery_distributions(sipp_donor)
    person = frame.table("person")
    age = _ages(person["age"])
    child = age < 15
    female = _female(person, child)
    source = person.loc[child, "person_source_id"]
    if source.isna().any():
        raise ValueError("Child disability requires complete person_source_id.")
    ids = source.map(lambda x: x.decode() if isinstance(x, bytes) else str(x))
    if ids.str.strip().eq("").any():
        raise ValueError("Child disability requires nonblank person_source_id.")
    keys, first, inverse = np.unique(
        ids.to_numpy(), return_index=True, return_inverse=True
    )
    age = age[child].astype(np.int64)
    if (age != age[first][inverse]).any() or (female != female[first][inverse]).any():
        raise ValueError("Child disability copies disagree on source age or sex.")

    # Use the nearest observed age for infants. Different salts keep ties
    # independent of the hot deck. Half a unit leaves each integer boundary
    # intact even if a uniform rounds to 1.0.
    donor_age = np.maximum(age[first], 1)
    donor_female = female[first]
    draw = stable_identity_uniforms(keys, seed=seed, salt="child_disability:donor")
    score = 0.5 * stable_identity_uniforms(keys, seed=seed, salt="child_disability:tie")
    for key in sorted(set(zip(donor_age, donor_female, strict=True))):
        if key not in distributions:
            raise ValueError(f"No positive-weight SIPP child donors for age/sex {key}.")
        cell = (donor_age == key[0]) & (donor_female == key[1])
        score[cell] += np.searchsorted(
            distributions[key][:-1], draw[cell], side="right"
        )
    result = np.zeros(len(person))
    result[child] = score[inverse]
    return result

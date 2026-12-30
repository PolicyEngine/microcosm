"""Opt-in related-subfamily pointers for the ACS unit builder."""

import numpy as np
import pandas as pd


def validate_family_codes(chunk: pd.DataFrame) -> None:
    """Validate before sampling, keeping Census blanks distinct from bad text."""
    for key, maximum in (("SFN", 4), ("SFR", 6)):
        raw = chunk[key].str.strip()
        numeric = pd.to_numeric(raw, errors="coerce")
        if (~raw.eq("") & ~numeric.isin(range(1, maximum + 1))).any():
            raise ValueError(
                f"ACS {key} must be blank or an integer from 1 to {maximum}"
            )
        chunk[key] = numeric.astype("Int8")
    if (chunk.SFN.isna() != chunk.SFR.isna()).any():
        raise ValueError("ACS SFN and SFR must both be blank or both present")


def _counts(labels: pd.Series, weights: pd.Series) -> dict:
    totals = weights.astype(float).groupby(labels).agg(records="size", weighted="sum")
    return totals.rename(index=str).to_dict("index")


def link_subfamilies(
    person: pd.DataFrame, household: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Consume SFN/SFR and fill only absent pointers on the sorted source rows."""
    number = person.pop("SFN").dropna()
    role = person.pop("SFR").loc[number.index].astype(int)
    rows = person.loc[number.index]
    # Only subfamily members enter the reductions. SFN repeats across homes.
    group = rows.groupby(["household_id", number], sort=False).ngroup()

    def count(mask: pd.Series) -> pd.Series:
        return mask.groupby(group).transform("sum")

    size = count(role.gt(0))
    couple = count(role.eq(1)).eq(2) & size.eq(2)
    children = count(role.eq(4))
    married = count(role.eq(2)).eq(2) & children.gt(0) & size.eq(children + 2)
    single = (
        count(role.eq(3)).eq(1)
        & size.gt(1)
        & (count(role.eq(5)).eq(size - 1) | count(role.eq(6)).eq(size - 1))
    )
    pattern = pd.Series(
        np.select(
            [couple, married, single],
            ["couple", "couple_with_children", "single_parent"],
            default="invalid_pattern",
        ),
        index=rows.index,
    )
    # A child already linked by RELSHIPP cannot be reassigned consistently.
    conflict = role.ge(4) & rows.PEPAR1.ne(0)
    pattern[count(conflict).gt(0)] = "invalid_pattern"
    unmarried = role.le(2) & rows.MAR.ne(1)
    pattern[(couple | married) & count(unmarried).gt(0)] = "unmarried"
    pattern[count(rows.RELSHIPP.isin([20, 21, 23])).gt(0)] = "reference_or_spouse"
    linked = pattern.isin(["couple", "couple_with_children", "single_parent"])

    parent = role.le(3)
    lines = rows.A_LINENO.where(parent).groupby(group)
    first = lines.transform("min")
    last = lines.transform("max")
    spouses = linked & role.le(2)
    child = linked & ~parent
    partner = first + last - rows.A_LINENO
    person.loc[spouses.index[spouses], "A_SPOUSE"] = partner[spouses].astype(int)
    person.loc[spouses.index[spouses], "A_MARITL"] = 1
    person.loc[child.index[child], "PEPAR1"] = first[child].astype(int)
    second = child & married
    person.loc[second.index[second], "PEPAR2"] = last[second].astype(int)

    members = count(child).where(parent).loc[linked].to_frame("own_children")
    members.index = pd.Index(rows.loc[linked, "source_row_id"])
    once = ~group.duplicated()
    weights = rows.SERIALNO.map(household.set_index("SERIALNO").WGTP)
    return members, {
        "patterns": _counts(pattern[once & linked], weights[once & linked]),
        "skipped": _counts(pattern[once & ~linked], weights[once & ~linked]),
        "people_by_relshipp": _counts(rows.RELSHIPP[linked], rows.PWGTP[linked]),
    }

"""Estimate full-time attendance among ACS college students after transfer.

High school only counts through age 17 in the engine's school rules. Even
when microunit claims a 19-year-old high school student, this flag is false.
"""

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_local_ssi_disability import _acs_draw_keys
from microcosm.build.us_runtime.acs_transfer import resolve_acs_donor_channel
from microcosm.build.us_runtime.support_provenance import BASE_ASEC_SUPPORT_CHANNEL
from microcosm.frame import Frame

FLAG = "is_full_time_college_student"
HOURS = "weekly_hours_worked_before_lsr"
AGES = ("15-18", "19-21", "22-23", "24-29", "30+")
WORK = ("0", "1-19", "20-34", "35+")


def _bands(rows):
    age = pd.to_numeric(rows["age"])
    hours = pd.to_numeric(rows[HOURS]).fillna(0)
    return np.digitize(age, [15, 19, 22, 24, 30]) - 1, np.digitize(hours, [1, 20, 35])


def _shares(donor):
    asec, channel = resolve_acs_donor_channel(donor, BASE_ASEC_SUPPORT_CHANNEL)
    rows = asec.table("person")
    for name in ("A_HSCOL", FLAG, "age", HOURS):
        if name not in rows:
            raise ValueError(f"ACS student rule requires donor {name}")
    college = pd.to_numeric(rows["A_HSCOL"]).eq(2).fillna(False).to_numpy(bool)
    students = rows.loc[college]
    flags = students[FLAG]
    weights = np.asarray(asec.resolve_weights("person").values, dtype=float)[college]
    if not flags.isin([0, 1]).all() or not weights.sum() > 0:
        raise ValueError("Expected weighted ASEC college students with full-time flags")
    values = flags.to_numpy(float)
    age, hours = _bands(students)
    rates = np.zeros((len(AGES), len(WORK)))
    cells = {}
    for i, band in enumerate(AGES):
        same_age = age == i
        cells[band] = {}
        for j, work in enumerate(WORK):
            cell = same_age & (hours == j)
            selected, source = cell, "cell"
            if cell.sum() < 100:
                selected, source = same_age, "age"
                if same_age.sum() < 100:
                    selected, source = np.ones(len(age), bool), "all"
            rate = float(np.average(values[selected], weights=weights[selected]))
            rates[i, j] = rate
            cells[band][work] = {
                "source": source,
                "cell_records": int(cell.sum()),
                "records": int(selected.sum()),
                "share": rate,
            }
    return rates, {"channel": channel, "cells": cells}


def with_acs_local_student_flag(frame: Frame, donor: Frame, *, seed: int):
    """Replace the transferred flag on the ACS-only frame before pooling."""
    rates, receipt = _shares(donor)
    rows = frame.table("person")
    before = rows[FLAG].fillna(False).to_numpy(bool)
    college = pd.to_numeric(rows["SCHG"]).isin([15, 16]).to_numpy(bool)
    age, hours = _bands(rows)
    draw = college & (age >= 0)
    after = np.zeros(len(rows), bool)
    if draw.any():
        keys = _acs_draw_keys(frame.table("household"), rows.loc[draw])
        uniforms = stable_identity_uniforms(
            keys.tolist(), seed=int(seed), salt="acs_college_full_time_v1"
        )
        after[draw] = uniforms < rates[age[draw], hours[draw]]
    receipt["by_age"] = {
        name: {
            "records": int((age == i).sum()),
            "before": int(before[age == i].sum()),
            "after": int(after[age == i].sum()),
        }
        for i, name in enumerate(AGES)
    }
    receipt["agreement"] = {
        "records": len(rows),
        "matches": int((college == before).sum()),
    }
    return frame.replace_tables(person=rows.assign(**{FLAG: after})), receipt


def with_acs_own_children(frame: Frame):
    """Count all own children for the reference couple, preserving parent IDs."""
    rows = frame.table("person")
    relationship = pd.to_numeric(rows["RELSHIPP"])
    counts = (
        relationship.isin([25, 26, 27])
        .groupby(rows["person_household_id"], sort=False)
        .transform("sum")
    )
    before = rows["own_children_in_household"]
    after = before.mask(relationship.isin([20, 21, 23]), counts)
    changed = before.ne(after)
    transitions = pd.DataFrame({"old": before[changed], "new": after[changed]})
    receipt = {
        "changed": len(transitions),
        "transitions": [
            {"old": int(old), "new": int(new), "records": int(n)}
            for (old, new), n in transitions.value_counts().items()
        ],
    }
    result = frame.replace_tables(person=rows.assign(own_children_in_household=after))
    return result, receipt

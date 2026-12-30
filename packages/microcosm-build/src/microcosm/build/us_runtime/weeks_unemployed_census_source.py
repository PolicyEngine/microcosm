"""Check carried unemployment weeks against the pool's pinned person files."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.frame import Frame

from .spm_role_source import (
    ASEC_SPM_ROLE_SOURCES,
    _exact_person_keys,
    read_pinned_asec_person_columns,
)


def needs_2022_weeks_source(frame: Frame) -> bool:
    person = frame.table("person")
    return "source_year" in person and bool(
        pd.to_numeric(person["source_year"], errors="raise").eq(2022).any()
    )


def verify_carried_weeks(
    person: pd.DataFrame, paths: Mapping[int, Path]
) -> dict[str, object]:
    """Compare each sampled person, allowing unused rows in the full member."""

    years = pd.to_numeric(person["source_year"], errors="raise")
    if set(years.unique()) != set(paths) or 2022 in paths:
        raise ValueError("LKWEEKS source years disagree with the carried pool.")
    if "LKWEEKS" not in person:
        raise ValueError("Missing carried LKWEEKS.")
    for year, path in paths.items():
        label = f"ASEC {year} LKWEEKS"
        pin = ASEC_SPM_ROLE_SOURCES[year]
        if pin.income_year != year or pin.survey_year != year + 1:
            raise ValueError(f"{label} member pin has the wrong year.")
        source, _ = read_pinned_asec_person_columns(
            path, pin, label, ("PERIDNUM", "PH_SEQ", "P_SEQ", "A_LINENO", "LKWEEKS")
        )
        if len(source) != pin.persons:
            raise ValueError(f"{label} member row count mismatch.")
        target = person.loc[years.eq(year)]
        keys = _exact_person_keys(target["PERIDNUM"], label)
        source.index = _exact_person_keys(source["PERIDNUM"], label)
        if not source.index.is_unique or not keys.is_unique:
            raise ValueError(f"{label} duplicate PERIDNUM.")
        if not keys.isin(source.index).all():
            raise ValueError(f"{label} missing PERIDNUM.")
        aligned = source.reindex(keys)
        for column in ("PH_SEQ", "P_SEQ", "A_LINENO", "LKWEEKS"):
            field = column
            if column == "PH_SEQ" and "source_household_id" in target:
                field = "source_household_id"
            if field not in target:
                continue
            expected = aligned[column].to_numpy(dtype=float)
            actual = target[field].to_numpy(dtype=float)
            valid = np.isfinite(expected) & (expected == np.floor(expected))
            if column == "LKWEEKS":
                valid &= (expected >= -1) & (expected <= 52)
            if not (valid & (expected == actual)).all():
                raise ValueError(f"{label} invalid or mismatched {field}.")
    return {"rows": len(person), "income_years": sorted(paths)}

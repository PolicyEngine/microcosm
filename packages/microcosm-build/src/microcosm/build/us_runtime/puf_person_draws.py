"""Keep survey answers on dependents when updating copied people."""

import numpy as np
import pandas as pd

from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    tax_unit_filer_mask,
)
from microcosm.frame import copy_for_pandas_writes


def person_filers(person: pd.DataFrame) -> np.ndarray:
    if TAX_UNIT_ROLE_COLUMN not in person:
        raise ValueError(f"PUF person draws require {TAX_UNIT_ROLE_COLUMN}.")
    return tax_unit_filer_mask(person[TAX_UNIT_ROLE_COLUMN])


def write_puf_person_draws(
    frame: pd.DataFrame, puf_mask: pd.Series, draws: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Consume every prediction in order, writing only heads and spouses."""
    try:
        filers = person_filers(frame)
    except ValueError as error:
        raise SourceRuntimeError(str(error)) from error
    copies = puf_mask.to_numpy(dtype=bool)
    dependents = copies & ~filers
    result = copy_for_pandas_writes(frame)
    for column, values in draws.items():
        before = pd.to_numeric(frame.loc[dependents, column], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        if not np.isfinite(before).all():
            raise SourceRuntimeError(f"Nonfinite dependent survey value in {column}.")
        result.loc[copies & filers, column] = values[filers[copies]]
        after = pd.to_numeric(result.loc[dependents, column], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        changed = np.count_nonzero(after != before)
        if changed:
            raise SourceRuntimeError(
                f"{column} changed on {changed} copied dependent(s)."
            )
    return result

"""CPS-named donor-model predictors of ACS rows (ACS local lane).

The donor release's SIPP tip, CPS ORG wage and SCF auto-loan models read
CPS-named predictors the ACS does not carry under those names: the detailed
Census occupation code (``PEIOOCC``), the 53-category occupation recode
(``POCCU2``), the longest-job industry recodes (``WEIND``, ``WEMIND``), weeks
worked (``WKSWORK``), and race and Hispanic origin (``PRDTRACE``,
``PRDTHSP``). The national build gives its ACS people these through the
release predictor crosswalk (:mod:`~.acs_release_predictors`). The local
lane's three OBBBA input stages (:mod:`~.acs_local_tips`,
:mod:`~.acs_local_overtime` and :mod:`~.acs_local_auto_loans`,
microcosm#1720) build them from the ACS rows' own items with the same
crosswalk, for the model call alone: the frame each stage returns keeps its
native ACS columns and gains only the stage's outputs.

The job codes come from
:func:`~.acs_release_predictors.crosswalk_acs_occupation_and_work_experience`,
which the native mapping has already run on the same rows. Race and Hispanic
origin come from this module, with the crosswalk's own maps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_release_predictors import (
    _ACS_HISP_TO_CONSUMED_PRDTHSP,
    ACS_RAC1P_TO_CONSUMED_PRDTRACE,
)

__all__ = [
    "ACS_LOCAL_OBBBA_INPUTS_ISSUE",
    "ACS_RACE_SOURCE_COLUMNS",
    "AcsLocalDonor",
    "acs_cps_race_predictors",
    "fill_missing_cells",
    "json_ready",
    "universe_amount",
    "weighted_share",
]

#: The ACS local lane's line for the three OBBBA inputs on ACS rows: tips,
#: the FLSA overtime premium and qualified car-loan interest.
ACS_LOCAL_OBBBA_INPUTS_ISSUE = "microcosm#1720"
#: ACS race (``RAC1P``) and Hispanic origin (``HISP``), asked of every person.
ACS_RACE_SOURCE_COLUMNS: tuple[str, ...] = ("RAC1P", "HISP")
_RACE_MAPS: tuple[tuple[str, str, Mapping[int, int]], ...] = (
    ("RAC1P", "PRDTRACE", ACS_RAC1P_TO_CONSUMED_PRDTRACE),
    ("HISP", "PRDTHSP", _ACS_HISP_TO_CONSUMED_PRDTHSP),
)


@dataclass(frozen=True)
class AcsLocalDonor:
    """A donor table loaded and verified for an ACS local stage.

    ``identity`` is what the stage's receipt records about the source file:
    its path and pinned digests.
    """

    table: pd.DataFrame
    identity: Mapping[str, Any]


def acs_cps_race_predictors(person: pd.DataFrame) -> pd.DataFrame:
    """``PRDTRACE`` and ``PRDTHSP`` from ACS ``RAC1P`` and ``HISP``.

    The release predictor crosswalk's maps, as the national build applies
    them to its ACS people: the donor models read White (1), Black (2),
    Asian (4) and a residual Other bin (3), and Hispanic origin only as zero
    or positive, so ``HISP`` 1 (not Hispanic) is 0 and 2 to 24 are 1.

    Args:
        person: ACS person rows carrying ``RAC1P`` and ``HISP``.

    Returns:
        ``PRDTRACE`` and ``PRDTHSP`` (int16) on ``person``'s index.

    Raises:
        ValueError: If either column is absent (the ACS loader reads both),
            or a value is blank or outside the 2024 codes.
    """

    missing = [column for column in ACS_RACE_SOURCE_COLUMNS if column not in person]
    if missing:
        raise ValueError(
            f"ACS race and Hispanic-origin predictors need person column(s) "
            f"{missing}; the ACS loader reads RAC1P and HISP "
            f"({ACS_LOCAL_OBBBA_INPUTS_ISSUE})."
        )
    result = pd.DataFrame(index=person.index)
    for source, target, codes in _RACE_MAPS:
        mapped = pd.to_numeric(person[source], errors="coerce").map(codes)
        invalid = mapped.isna()
        if invalid.any():
            examples = sorted(person.loc[invalid, source].astype(str).unique())[:5]
            raise ValueError(
                f"ACS {source} is blank or outside its 2024 codes on "
                f"{int(invalid.sum())} row(s); examples={examples}."
            )
        result[target] = mapped.to_numpy(dtype=np.int16)
    return result


def universe_amount(
    person: pd.DataFrame, column: str, *, minimum_age: int
) -> tuple[np.ndarray, int]:
    """A native ACS amount whose blank below ``minimum_age`` reads as 0.

    The ACS asks WAGP from age 15 and WKWN from 16. Below those ages the
    Census blank is the universe, and 0 is the reviewed fill's value there,
    as the donor models read a missing cell. A blank at or above the age is
    a defect.

    Returns:
        The values as float64, and how many blanks read as 0.

    Raises:
        ValueError: If ``column`` or an age is missing, or a blank sits in
            the item's universe.
    """

    if column not in person:
        raise ValueError(f"ACS person rows lack {column}.")
    age = pd.to_numeric(person["age"], errors="coerce")
    if age.isna().any():
        raise ValueError(f"Reading ACS {column} requires every age.")
    values = pd.to_numeric(person[column], errors="coerce")
    blank = values.isna()
    universe_blank = blank & age.ge(minimum_age)
    if universe_blank.any():
        raise ValueError(
            f"{int(universe_blank.sum())} ACS person(s) aged {minimum_age}+ have "
            f"a blank {column}."
        )
    return values.fillna(0.0).to_numpy(dtype=np.float64), int(blank.sum())


def fill_missing_cells(
    table: pd.DataFrame, column: str, values: np.ndarray
) -> tuple[np.ndarray, int, int]:
    """``column`` with ``values`` written into its missing cells only.

    Returns:
        The merged column in ``values``' dtype, the filled cells and the
        stored cells kept.
    """

    values = np.asarray(values)
    if column not in table:
        return values, len(values), 0
    present = table[column].notna().to_numpy(dtype=bool)
    merged = (
        table[column]
        .astype(object)
        .where(present, pd.Series(values, index=table.index, dtype=object))
    )
    return (
        merged.to_numpy().astype(values.dtype),
        int((~present).sum()),
        int(present.sum()),
    )


def weighted_share(weights: np.ndarray, mask: np.ndarray) -> float:
    """The weighted share of ``mask``; 0 when the weights sum to 0."""

    total = float(weights.sum())
    return float(weights[mask].sum()) / total if total > 0 else 0.0


def json_ready(value: Any) -> Any:
    """``value`` with NumPy scalars made Python scalars, recursively."""

    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value

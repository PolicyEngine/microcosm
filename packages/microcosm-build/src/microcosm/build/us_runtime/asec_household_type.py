"""Census ASEC HRHTYPE codes, carried from the raw household table.

Codes 1–8 identify housing units and codes 9 and 10 identify group quarters.
Filtering housing targets by this code is future work. Both groups belong
to the CPS SPM universe.
"""

import pandas as pd

ASEC_HOUSEHOLD_KIND_COLUMN = "HRHTYPE"
ASEC_HOUSING_UNIT_KINDS = tuple(range(1, 9))
ASEC_GROUP_QUARTERS_KINDS = (9, 10)
ASEC_HOUSEHOLD_KINDS = (*ASEC_HOUSING_UNIT_KINDS, *ASEC_GROUP_QUARTERS_KINDS)
ASEC_HOUSEHOLD_KIND_STORAGE = (
    "On frames with ASEC households, HRHTYPE must have an integer or "
    "floating-point dtype. Numbers in an object column are rejected. "
    "Each ASEC code must equal an integer from 1 to 10 exactly. "
    "On frames without ASEC households, the SPM classifier accepts an "
    "all-null household HRHTYPE column of any dtype. "
    "The person table may not carry HRHTYPE, even if every value is null."
)


def valid_asec_household_kinds(kinds: pd.Series) -> pd.Series:
    """Check storage before exact code membership so True cannot stand for 1."""
    if not (
        pd.api.types.is_integer_dtype(kinds.dtype)
        or pd.api.types.is_float_dtype(kinds.dtype)
    ):
        return pd.Series(False, index=kinds.index)
    return kinds.isin(ASEC_HOUSEHOLD_KINDS)

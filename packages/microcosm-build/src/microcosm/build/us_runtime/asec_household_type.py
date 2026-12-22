"""Census ASEC HRHTYPE codes, carried from the raw household table.

Codes 1–8 identify housing units and codes 9 and 10 identify group quarters.
Filtering housing targets by this code is future work. Both groups belong
to the CPS SPM universe.
"""

import numpy as np
import pandas as pd

ASEC_HOUSEHOLD_KIND_COLUMN = "HRHTYPE"
ASEC_HOUSING_UNIT_KINDS = tuple(range(1, 9))
ASEC_GROUP_QUARTERS_KINDS = (9, 10)
ASEC_HOUSEHOLD_KINDS = (*ASEC_HOUSING_UNIT_KINDS, *ASEC_GROUP_QUARTERS_KINDS)
ASEC_HOUSEHOLD_KIND_STORAGE = (
    "On frames with ASEC households, HRHTYPE requires an integer or "
    "floating-point dtype or an object column of Python or NumPy integers "
    "or floats. Booleans and durations cannot supply codes. "
    "Each ASEC code must equal an integer from 1 to 10 exactly. "
    "On frames without ASEC households, the SPM classifier accepts an "
    "all-null household HRHTYPE column of any dtype. "
    "The person table may not carry HRHTYPE, even if every value is null."
)


def invalid_household_kinds(
    codes: pd.Series, allowed: tuple[int, ...]
) -> tuple[pd.Series, str]:
    """Return the invalid rows and describe the storage without quoting codes.

    Stacking pads each survey's integer codes with None, producing an object
    column. Accept Python and NumPy integers and floats in that storage.
    Unsupported storage invalidates the column before exact code membership.
    """
    storage = f"dtype {codes.dtype}"
    if codes.dtype == object:
        for value in codes.dropna():
            # bool subclasses int and NumPy durations are instances of np.integer.
            if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                storage = f"{storage}, type {type(value).__name__}"
                return pd.Series(True, index=codes.index), storage
    elif not (
        pd.api.types.is_integer_dtype(codes.dtype)
        or pd.api.types.is_float_dtype(codes.dtype)
    ):
        return pd.Series(True, index=codes.index), storage
    return ~codes.isin(allowed), storage

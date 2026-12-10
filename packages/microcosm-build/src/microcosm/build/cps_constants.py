"""Shared CPS ASEC code tables.

These mappings are static code-system facts that more than one US build
module reads: the post-export population-structure holdout
(:mod:`microcosm.build.us_runtime.population_structure_holdout`) and the
annual static-aging builder (:mod:`microcosm.build.us_annual_static_aging`).
Keep their literal definitions here so consumers import one reviewed value.

This module imports nothing beyond the standard library, so a consumer
outside :mod:`microcosm.build.us_runtime` (the annual builder) reads these
tables without running that package's initializer, which imports dozens of
its runtime modules.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

__all__ = [
    "A_MARITL_SS_AREA_STATUS",
    "A_MARITL_STATUS",
]

#: CPS ASEC ``A_MARITL`` -> the ACS B12002 status rows. Code 3 (spouse absent,
#: not separated) matches B12002's "married, spouse absent: other" row, so it
#: counts as married in both sources.
A_MARITL_STATUS: Mapping[int, str] = MappingProxyType(
    {
        1: "married",
        2: "married",
        3: "married",
        4: "widowed",
        5: "divorced",
        6: "separated",
        7: "never_married",
    }
)
#: The same codes in the four statuses of the Social Security area population
#: projections (SSA's Trustees Report table and CBO's): never married, married,
#: widowed and divorced. Both count separated persons (code 6) as married.
A_MARITL_SS_AREA_STATUS: Mapping[int, str] = MappingProxyType(
    {
        code: "married" if status == "separated" else status
        for code, status in A_MARITL_STATUS.items()
    }
)

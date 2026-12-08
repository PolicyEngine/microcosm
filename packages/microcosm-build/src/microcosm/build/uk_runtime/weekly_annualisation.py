"""The weeks the UK spine counts in a year when it annualises a weekly amount.

52, since María's rulings of 2026-10-20 and 2026-10-23: the engine reads an
annual amount back to a weekly one at 52 in its weekly rules (the benefit
caps, the non-dependant deductions, the hours tests), so a weekly amount
annualised at 365.25 / 7 would read 0.34% above itself there. ``frs_spine``
annualises the FRS's weekly amounts with it and ``private_rent_localisation``
the weekly rents it reads. LCFS spending keeps 365.25 / 7
(``lcfs_consumption``) and NTS trips 52.14 (``nts_bus_travel``): no weekly
rule reads them back, and each holds its own figure.

This module holds the figure alone, so both readers key on it without the
rent stage keying on ``frs_spine`` (microcosm#1815; each held its own copy
before, with a test that held the two equal).
"""

from __future__ import annotations

__all__ = ["WEEKS_IN_YEAR"]

WEEKS_IN_YEAR = 52

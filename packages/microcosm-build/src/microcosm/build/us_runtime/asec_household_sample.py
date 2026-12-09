"""A seeded sample of whole Census households in each pooled ASEC year.

Placeholder for tracker task 2.7 · 3: the names its tests call, without the
draw.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = [
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME",
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND",
    "ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION",
    "AsecHouseholdSample",
    "asec_household_sample_count",
    "draw_asec_households",
]

ASEC_HOUSEHOLD_SAMPLE_RECEIPT_KIND = "us_base_build_asec_household_sample"
ASEC_HOUSEHOLD_SAMPLE_RECEIPT_SCHEMA_VERSION = 1
ASEC_HOUSEHOLD_SAMPLE_RECEIPT_FILENAME = "sample_receipt.json"


@dataclass(frozen=True)
class AsecHouseholdSample:
    fraction: float
    seed: int = 0

    def record(self) -> dict[str, object]:
        return {}


def asec_household_sample_count(households: int, fraction: float) -> int:
    return households


def draw_asec_households(
    household: pd.DataFrame,
    person: pd.DataFrame,
    *,
    year: int,
    sample: AsecHouseholdSample,
    weight_scale: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    return household, person, {}


def pending_asec_household_sample_receipt(
    sample: AsecHouseholdSample, *, output_h5: Path
) -> dict[str, object]:
    return {}


def asec_household_sample_receipt(
    sample: AsecHouseholdSample,
    *,
    base_source: Mapping[str, Any],
    inputs: Mapping[str, Mapping[str, Any]],
    output_h5: Path,
    output_sha256: str,
    households: int,
) -> dict[str, object]:
    return {}

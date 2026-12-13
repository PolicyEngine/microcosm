"""A complete UK reform validation for tests.

Each configured HMRC ready-reckoner reform is scored on a stand-in dataset
whose simulated budget effect equals HMRC's figure, so the file passes every
check the cut runner, the certifier and the assembler apply to it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from microcosm.build.uk_runtime.reform_validation import (
    UKReformSpec,
    load_uk_reform_specs,
    uk_reform_validation_payload,
    write_uk_reform_validation,
)

#: Weighted totals of the budget measures on the stand-in dataset, in GBP.
STAND_IN_BASELINE_TOTALS: Mapping[str, float] = {
    "income_tax": 3.0e11,
    "national_insurance": 1.5e11,
    "vat": 1.7e11,
    "child_benefit": 1.3e10,
}


def stand_in_simulate(spec: UKReformSpec | None) -> dict[str, float]:
    """The measures' totals under ``spec``, or under current law for None.

    A reform moves its measure by HMRC's figure, in the direction its budget
    effect is read, so the simulated budget effect equals the official one.
    """

    totals = dict(STAND_IN_BASELINE_TOTALS)
    if spec is not None:
        if spec.effect_direction == "reform_minus_baseline":
            totals[spec.measure] += spec.official_score
        else:
            totals[spec.measure] -= spec.official_score
    return totals


def complete_uk_reform_validation(
    *,
    dataset_sha256: str,
    release_id: str = "microcosm-uk-2024-25-national",
    dataset_filename: str = "microcosm_uk_2024_25.h5",
) -> dict[str, object]:
    return uk_reform_validation_payload(
        specs=load_uk_reform_specs(),
        simulate=stand_in_simulate,
        release_id=release_id,
        dataset_filename=dataset_filename,
        dataset_sha256=dataset_sha256,
    )


def write_complete_uk_reform_validation(
    path: Path, *, dataset_sha256: str, **fields: str
) -> Path:
    write_uk_reform_validation(
        complete_uk_reform_validation(dataset_sha256=dataset_sha256, **fields), path
    )
    return path

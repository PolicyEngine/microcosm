"""Bounded file loading for the processed-PUF tax-unit donor.

This module owns only the input boundary: it reads the root arrays from one
explicit processed PUF HDF5 file, aligns them to E00100 and to Schedule E
line 32 by entity and its passive subset from one explicit source-year PUF
CSV, prepares the donor's declared aging to the build year from the consumer
feed (microcosm#1248), and delegates donor construction to the shared
runtime.
It does not acquire data, choose a donor source, or relax the source-year
alignment checks.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.puf_donor_aging import prepare_us_puf_donor_aging
from microcosm.build.us_runtime.puf_source_agi import (
    source_year_puf_adjusted_gross_income,
)
from microcosm.build.us_runtime.puf_source_schedule_e import (
    processed_puf_tax_unit_partnership_s_corp_income,
    source_year_puf_partnership_s_corp_income,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_SE_HEALTH_DEDUCTION,
    puf_tax_unit_donor_from_arrays,
)

__all__ = ["load_puf_tax_unit_donor"]


def load_puf_tax_unit_donor(
    processed_puf_h5: str | Path,
    source_year_puf_csv: str | Path | None,
    *,
    donor_build_summary: dict[str, object] | None = None,
    facts: Iterable[object] | None = None,
    build_year: int | None = None,
) -> pd.DataFrame:
    """Load a processed PUF donor with source-year E00100 alignment.

    Args:
        processed_puf_h5: Explicit processed PUF HDF5 artifact. Every
            root-level dataset is passed unchanged to
            :func:`puf_tax_unit_donor_from_arrays`.
        source_year_puf_csv: Explicit restricted source-year PUF CSV used only
            by :func:`source_year_puf_adjusted_gross_income` and
            :func:`source_year_puf_partnership_s_corp_income`.
        donor_build_summary: Optional mutable receipt populated by shared donor
            construction, including capital-gains and mortgage-quarantine
            diagnostics, and the Schedule E line-32 alignment receipt under
            ``schedule_e_line_32``, and the aging receipt under
            ``donor_aging``.
        facts: The consumer feed's facts, which give the donor's anchors and
            the targets' factors. With ``build_year``, the donor ages to that
            year (:mod:`~microcosm.build.us_runtime.puf_donor_aging`). Both
            are required: the loader never returns an unaged donor.
        build_year: The year the donor ages to.

    Returns:
        The tax-unit-grain PUF donor used by the support-transfer stages.

    Raises:
        ValueError: If the source-year path is absent or its records do not
            align exactly to the processed PUF IDs and weights, ``facts`` or
            ``build_year`` is missing, or the donor does not carry the levels
            that its aging declares.
    """

    if facts is None or build_year is None:
        raise ValueError(
            "The PUF donor loader needs both the feed facts and the build year: "
            "it ages the donor to that year by us/puf_donor_aging.json "
            "(microcosm#1248)."
        )
    arrays = _read_processed_puf_arrays(Path(processed_puf_h5))
    if source_year_puf_csv is None:
        raise ValueError(
            "--puf-source-year-csv is required to align nonzero E19200 records "
            "to the published TY2015 SOI AGI bands."
        )
    adjusted_gross_income = source_year_puf_adjusted_gross_income(
        Path(source_year_puf_csv),
        processed_tax_unit_ids=arrays["tax_unit_id"],
        processed_tax_unit_weights=arrays["household_weight"],
    )
    schedule_e_receipt: dict[str, object] = {}
    schedule_e = source_year_puf_partnership_s_corp_income(
        Path(source_year_puf_csv),
        processed_tax_unit_ids=arrays["tax_unit_id"],
        processed_tax_unit_weights=arrays["household_weight"],
        processed_nonpassive_partnership_s_corp_income=(
            processed_puf_tax_unit_partnership_s_corp_income(arrays)
        ),
        receipt=schedule_e_receipt,
    )
    donor_aging = prepare_us_puf_donor_aging(
        facts=facts,
        build_year=build_year,
        arrays=arrays,
        source_year_puf_csv=Path(source_year_puf_csv),
    )
    donor = puf_tax_unit_donor_from_arrays(
        arrays,
        adjusted_gross_income=adjusted_gross_income,
        schedule_e_partnership_s_corp=schedule_e,
        donor_build_summary=donor_build_summary,
        donor_aging=donor_aging,
    )
    if donor_build_summary is not None:
        donor_build_summary["schedule_e_line_32"] = schedule_e_receipt
    # Aging checks every output. Only the national base draws this column.
    if PUF_SE_HEALTH_DEDUCTION in donor:
        donor.drop(columns=PUF_SE_HEALTH_DEDUCTION, inplace=True)
    return donor


def _read_processed_puf_arrays(path: Path) -> dict[str, np.ndarray]:
    """Read root datasets without interpreting or rewriting stored arrays."""

    import h5py

    with h5py.File(path, "r") as h5:
        return {name: np.asarray(dataset) for name, dataset in h5.items()}

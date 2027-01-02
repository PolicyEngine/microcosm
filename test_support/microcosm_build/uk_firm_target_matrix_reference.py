"""The UK firm target matrix exactly as it was built before the registry.

A verbatim copy of ``build_firm_target_matrix``, ``UKFirmTargetLayout``,
``_target_loss_weights`` and ``_row_lookup`` as
``uk_runtime/firm_generation.py`` defined them at 1e581cbf8, when the targets
moved to ``uk_runtime/firm_targets.py`` (microcosm#2090). The differential
tests hold the matrix, the values, the names and the loss weights compiled from
the registry to this copy. Do not edit it; it is the "before" of a pure move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from torch import Tensor

from microcosm.build.uk_runtime.firm_generation import (
    EMPLOYMENT_BANDS,
    HMRC_BAND_COLUMNS,
    VAT_LIABILITY_BANDS_CALIBRATED,
    UKFirmGenerationConfig,
    UKFirmSourceData,
    _as_numpy,
    _employment_targets,
    _hmrc_band_targets_for_vintage,
    _vat_liability_band_targets_for_vintage,
    _vintage_column_value,
    hmrc_sector_targets,
    map_to_hmrc_band_indices,
)


@dataclass(frozen=True)
class UKFirmTargetLayout:
    """Target row layout in the generated calibration matrix.

    Rows run: HMRC registered-trader counts for all eight HMRC turnover bands
    (``Negative_or_Zero`` included, since its traders enter the solve), the
    ONS frame population, HMRC registered traders by sector, ONS employment
    bands, optional net VAT by sector, then net VAT by calibrated band.
    """

    n_sectors: int
    n_vat_sectors: int

    @property
    def n_turnover(self) -> int:
        return len(HMRC_BAND_COLUMNS)

    @property
    def n_population(self) -> int:
        return 1

    @property
    def n_employment(self) -> int:
        return len(EMPLOYMENT_BANDS)

    @property
    def n_vat_bands(self) -> int:
        return len(VAT_LIABILITY_BANDS_CALIBRATED)

    @property
    def turnover_start(self) -> int:
        return 0

    @property
    def population_start(self) -> int:
        return self.turnover_start + self.n_turnover

    @property
    def sector_start(self) -> int:
        return self.population_start + self.n_population

    @property
    def employment_start(self) -> int:
        return self.sector_start + self.n_sectors

    @property
    def vat_sector_start(self) -> int:
        return self.employment_start + self.n_employment

    @property
    def vat_band_start(self) -> int:
        return self.vat_sector_start + self.n_vat_sectors

    @property
    def n_targets(self) -> int:
        return self.vat_band_start + self.n_vat_bands


def build_firm_target_matrix(
    config: UKFirmGenerationConfig,
    turnover_values: np.ndarray | Tensor,
    sic_codes: np.ndarray | Tensor,
    employment_band_indices: np.ndarray | Tensor,
    data: UKFirmSourceData,
    *,
    propensity: np.ndarray,
    frame_mask: np.ndarray,
    vat_liability_if_registered_k: np.ndarray,
) -> tuple[sparse.csr_array, np.ndarray, UKFirmTargetLayout, tuple[str, ...]]:
    """Construct the firm calibration matrix (float32 CSR) and target vector.

    Two universes (paper issue #37). ONS-frame rows (population, employment
    bands) give frame rows a one and appended HMRC traders a zero. HMRC
    registered-trader rows (counts by band and sector, net VAT by sector and
    calibrated band) give every row its registration ``propensity``; net-VAT
    rows multiply it by the row's liability-if-registered in thousands of
    pounds. The matrix is assembled from COO triples, never densified.
    """

    threshold = float(config.vat_threshold)
    turnover = _as_numpy(turnover_values, np.float64)
    sic = _as_numpy(sic_codes, np.int64)
    employment_band = _as_numpy(employment_band_indices, np.int64)
    frame = np.asarray(frame_mask, dtype=bool)
    prop = np.asarray(propensity, dtype=np.float64)
    liability = np.asarray(vat_liability_if_registered_k, dtype=np.float64)
    n_firms = len(turnover)
    for name, values in (
        ("sic_codes", sic),
        ("employment_band_indices", employment_band),
        ("frame_mask", frame),
        ("propensity", prop),
        ("vat_liability_if_registered_k", liability),
    ):
        if values.shape != (n_firms,):
            raise ValueError(f"{name} has shape {values.shape}; expected ({n_firms},).")

    hmrc_bands = _hmrc_band_targets_for_vintage(
        data.hmrc_population_band,
        config.data_vintage,
    )
    vat_liability_bands = _vat_liability_band_targets_for_vintage(
        data.hmrc_liability_band,
        config.data_vintage,
    )
    sector_targets = hmrc_sector_targets(data, config.data_vintage)
    if config.calibrate_vat_liability_sector:
        vat_sector_rows = data.hmrc_liability_sector[
            data.hmrc_liability_sector["Trade_Sector"] != "Total"
        ].copy()
    else:
        vat_sector_rows = data.hmrc_liability_sector.iloc[0:0].copy()

    layout = UKFirmTargetLayout(
        n_sectors=len(sector_targets),
        n_vat_sectors=len(vat_sector_rows),
    )
    band_indices = map_to_hmrc_band_indices(
        torch.as_tensor(turnover, dtype=torch.float32),
        threshold,
    ).numpy()
    columns = np.arange(n_firms, dtype=np.int64)
    row_blocks: list[np.ndarray] = []
    column_blocks: list[np.ndarray] = []
    value_blocks: list[np.ndarray] = []

    def add(rows: np.ndarray, mask: np.ndarray, values: np.ndarray) -> None:
        row_blocks.append(np.asarray(rows, dtype=np.int64)[mask])
        column_blocks.append(columns[mask])
        value_blocks.append(np.asarray(values, dtype=np.float32)[mask])

    # HMRC registered-trader counts by turnover band: row b for band b.
    add(layout.turnover_start + band_indices, prop != 0, prop)
    target_names = [f"hmrc_vat_population/{band}" for band in HMRC_BAND_COLUMNS]

    # ONS frame population.
    add(
        np.full(n_firms, layout.population_start),
        frame,
        np.ones(n_firms),
    )
    target_names.append("ons_firm_population/total")

    sector_codes = list(sector_targets)
    sector_row = _row_lookup(sic, sector_codes, layout.sector_start)
    add(sector_row, (sector_row >= 0) & (prop != 0), prop)
    target_names.extend(f"hmrc_vat_population_sector/{code}" for code in sector_codes)

    add(
        layout.employment_start + employment_band,
        frame,
        np.ones(n_firms),
    )
    target_names.extend(f"ons_firm_employment/{band}" for band in EMPLOYMENT_BANDS)

    weighted_liability = liability * prop
    vat_sector_codes = [
        int(row["Trade_Sector"]) for _, row in vat_sector_rows.iterrows()
    ]
    vat_sector_row = _row_lookup(sic, vat_sector_codes, layout.vat_sector_start)
    add(
        vat_sector_row,
        (vat_sector_row >= 0) & (weighted_liability != 0),
        weighted_liability,
    )
    target_names.extend(
        f"hmrc_vat_liability_sector/{code}" for code in vat_sector_codes
    )

    band_row = np.full(n_firms, -1, dtype=np.int64)
    for offset, band in enumerate(VAT_LIABILITY_BANDS_CALIBRATED):
        band_row[band_indices == HMRC_BAND_COLUMNS.index(band)] = (
            layout.vat_band_start + offset
        )
    add(band_row, (band_row >= 0) & (weighted_liability != 0), weighted_liability)
    target_names.extend(
        f"hmrc_vat_liability/{band}" for band in VAT_LIABILITY_BANDS_CALIBRATED
    )

    rows = np.concatenate(row_blocks)
    index_dtype = (
        np.int32
        if max(layout.n_targets, n_firms) < np.iinfo(np.int32).max
        else np.int64
    )
    matrix = sparse.csr_array(
        (
            np.concatenate(value_blocks),
            (
                rows.astype(index_dtype),
                np.concatenate(column_blocks).astype(index_dtype),
            ),
        ),
        shape=(layout.n_targets, n_firms),
        dtype=np.float32,
    )

    turnover_targets = [float(hmrc_bands[band]) for band in HMRC_BAND_COLUMNS]
    vat_sector_targets = [
        _vintage_column_value(row, config.data_vintage, "HMRC liability sectors")
        * 1000.0
        for _, row in vat_sector_rows.iterrows()
    ]
    vat_band_targets = [
        float(vat_liability_bands[band]) * 1000.0
        for band in VAT_LIABILITY_BANDS_CALIBRATED
    ]
    targets = np.asarray(
        turnover_targets
        + [float(data.ons_total)]
        + list(sector_targets.values())
        + list(_employment_targets(data.ons_employment).values())
        + vat_sector_targets
        + vat_band_targets,
        dtype=np.float64,
    )
    return matrix, targets, layout, tuple(target_names)


def _target_loss_weights(
    layout: UKFirmTargetLayout,
    config: UKFirmGenerationConfig,
) -> np.ndarray:
    weights = np.ones(layout.n_targets, dtype=np.float64)
    weights[layout.turnover_start : layout.turnover_start + layout.n_turnover] = (
        config.turnover_importance
    )
    weights[layout.population_start : layout.population_start + layout.n_population] = (
        config.population_importance
    )
    weights[layout.sector_start : layout.sector_start + layout.n_sectors] = (
        config.sector_importance
    )
    weights[layout.employment_start : layout.employment_start + layout.n_employment] = (
        config.employment_importance
    )
    weights[
        layout.vat_sector_start : layout.vat_sector_start + layout.n_vat_sectors
    ] = config.vat_liability_sector_importance
    weights[layout.vat_band_start : layout.vat_band_start + layout.n_vat_bands] = (
        config.vat_liability_band_importance
    )
    return weights


def _row_lookup(codes: np.ndarray, row_codes: list[int], start: int) -> np.ndarray:
    """Target row per firm for its code among ``row_codes``; -1 when absent."""

    rows = np.full(len(codes), -1, dtype=np.int64)
    if not row_codes:
        return rows
    ordered = np.asarray(row_codes, dtype=np.int64)
    order = np.argsort(ordered, kind="stable")
    sorted_codes = ordered[order]
    position = np.searchsorted(sorted_codes, codes)
    position = np.clip(position, 0, len(sorted_codes) - 1)
    found = sorted_codes[position] == codes
    rows[found] = start + order[position[found]]
    return rows

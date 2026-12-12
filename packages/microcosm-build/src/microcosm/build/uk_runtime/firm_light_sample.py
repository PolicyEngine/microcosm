"""A light sample of the UK firm table, drawn after the build (microcosm#1705).

Opt-in. The step reads a finished firm table (the parent: every attribute set,
weights solved), draws an exact number of its firms, refits their weights to
the parent's own totals and writes a second file. The parent is not changed.

Design E4 of the light sample prototype, ported without retuning:

1. **Chance of selection.** It rises with a firm's weighted share of eight
   totals (firms, turnover, employees, paybill, company profit, rateable
   value, net VAT, R&D spend) and of six groups near a tax threshold.
   Division, region x legal form and section x employee band cells are raised
   to an expected :data:`UK_FIRM_LIGHT_CELL_FLOOR` rows.
2. **Always kept.** Firms with at least :data:`UK_FIRM_LIGHT_KEEP_SHARE` of one
   of the eight totals, or whose chance reaches
   :data:`UK_FIRM_LIGHT_KEEP_CHANCE`. They keep their parent weight.
3. **Draw.** The household process's ``select_exact_k``, unchanged, after its
   own feasibility check.
4. **Refit.** The other rows start at parent weight over chance and are
   refitted to the parent's totals less the always-kept rows' part, with
   weight increases capped at :data:`UK_FIRM_LIGHT_MAX_WEIGHT_RATIO`.

Net VAT and the Employment Allowance come from the rule doubles of
``firm_tax_doubles.py``; policyengine-uk is not run.

Shared with the household process: the ``Frame`` and ``Target`` types (through
``firm_frame.py``), ``build_constraint_matrix``, ``select_exact_k`` and the
solver. Not shared: ``refit_l0_selection``, which refuses a draw that no L0
solve made, so the refit calls ``solve_constraint_system``, the same Adam
solve on a system already built. The chance of selection is a formula, not a
learned gate, because firm tax is concentrated and its thresholds are known.

The sample stands in for the parent's totals, so it carries the parent's
faults. It is not for industry by region or by size, single divisions, reform
effects by industry, lists of firms, or use as a calibration base.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_frame import (
    UK_FIRM_ENTITY,
    compile_uk_firm_targets,
    in_cell,
    uk_firm_frame,
)
from microcosm.build.uk_runtime.firm_table import validate_uk_firm_table
from microcosm.build.uk_runtime.firm_tax_doubles import (
    NIC_SECONDARY_RATE,
    NIC_SECONDARY_THRESHOLD_WEEKLY,
    UK_FIRM_TAX_DOUBLES_POLICYENGINE_UK_COMMIT,
    WEEKS_IN_YEAR,
    uk_firm_tax_doubles,
)
from microcosm.calibrate.exact_k import exact_k_design_feasibility, select_exact_k
from microcosm.calibrate.solve import solve_constraint_system
from microcosm.calibrate.target import Target
from microcosm.frame.weights import WeightKind

UK_FIRM_LIGHT_TABLE_FILE = "uk_firms_light.parquet"
UK_FIRM_LIGHT_RECEIPT_FILE = "uk_firms_light.receipt.json"
UK_FIRM_LIGHT_RECEIPT_SCHEMA_VERSION = 1
UK_FIRM_LIGHT_DESIGN = "E4"
UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN = "light_parent_weight"
UK_FIRM_LIGHT_PROBABILITY_COLUMN = "light_inclusion_probability"

#: Weight of the one-per-firm total in the score.
UK_FIRM_LIGHT_FIRM_TERM = 10.0
#: A firm with this share of one score total is always kept.
UK_FIRM_LIGHT_KEEP_SHARE = 5e-5
#: A firm whose chance reaches this is always kept.
UK_FIRM_LIGHT_KEEP_CHANCE = 0.999
#: Expected rows in each floor cell (or all its rows).
UK_FIRM_LIGHT_CELL_FLOOR = 40
#: Targets carried by fewer parent rows are dropped and listed.
UK_FIRM_LIGHT_MIN_PARENT_ROWS = 50
#: A kept target that no refitted row carries may miss by this share, no more.
UK_FIRM_LIGHT_MAX_UNCARRIED_MISS = 0.01
UK_FIRM_LIGHT_MAX_WEIGHT_RATIO = 2.0
UK_FIRM_LIGHT_EPOCHS = 1_000
UK_FIRM_LIGHT_LEARNING_RATE = 0.01
UK_FIRM_LIGHT_LOSS_CAP = 10.0
UK_FIRM_LIGHT_SOLVER_SEED = 42

# Band edges, in pounds or heads: band i is (edge[i-1], edge[i]], band 0 is
# everything up to the first edge, the last band everything above the last.
_EMPLOYEE_EDGES = (4, 9, 19, 49, 99, 249)
_TURNOVER_EDGES = (0, 90e3, 150e3, 300e3, 500e3, 1e6, 10e6)
_FINE_TURNOVER_EDGES = (0, 80e3, 85e3, 90e3, 95e3, 100e3, 105e3, 110e3, 150e3)
_PROFIT_EDGES = (0, 50e3, 250e3, 1.5e6, 10e6)
_FINE_PROFIT_EDGES = (0, 40e3, 50e3, 60e3, 200e3, 250e3, 300e3, 1.5e6)
_PAYBILL_EDGES = (0, 1e6, 2e6, 3e6, 4e6, 5e6, 10e6)
_NIC_EDGES = (0, 5e3, 20e3, 70e3, 100e3, 130e3)
_RATEABLE_VALUE_EDGES = (0, 12e3, 15e3, 51e3, 500e3)

#: Parent columns the step reads itself. The tax doubles read others, and take
#: policyengine-uk's default for one that is missing.
UK_FIRM_LIGHT_COLUMNS: tuple[str, ...] = (
    "firm_id",
    "firm_weight",
    "firm_turnover",
    "firm_employees",
    "firm_employees_below_secondary_threshold",
    "firm_paybill",
    "firm_paybill_below_secondary_threshold",
    "firm_taxable_trading_profit",
    "firm_rateable_value",
    "firm_qualifying_rd_expenditure",
    "firm_claims_employment_allowance",
    "firm_sic_section",
    "firm_sic_division",
    "firm_region",
    "firm_legal_form",
    "ons_legal_status",
    "ons_employment",
    "in_frame",
    "vat_registered",
)


@dataclass(frozen=True)
class _Cells:
    """A set of cells: one code per firm (-1 for none) and the cells' labels."""

    code: np.ndarray
    labels: tuple[str, ...]


@dataclass(frozen=True)
class UKFirmLightDesign:
    """Everything about a sample that does not depend on the draw's seed."""

    parent: pd.DataFrame
    rows: int
    probability: np.ndarray
    score_totals: Mapping[str, float]
    columns: pd.DataFrame
    targets: tuple[Target, ...]
    dropped_targets: tuple[dict[str, Any], ...]


def _band(values: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, dtype=np.float64), values, side="left")


def _banded(values: np.ndarray, edges: tuple[float, ...]) -> _Cells:
    text = [f"{edge:,.0f}" for edge in edges]
    labels = (
        f"up to {text[0]}",
        *(f"{low} to {high}" for low, high in zip(text[:-1], text[1:], strict=True)),
        f"over {text[-1]}",
    )
    return _Cells(_band(values, edges).astype(np.int16), labels)


def _grouped(values: pd.Series) -> _Cells:
    if not pd.api.types.is_integer_dtype(values):
        values = values.astype(str)
    code, labels = pd.factorize(values, sort=True)
    return _Cells(code.astype(np.int16), tuple(str(label) for label in labels))


def _where(mask: np.ndarray, cells: _Cells) -> _Cells:
    return _Cells(np.where(mask, cells.code, -1).astype(np.int16), cells.labels)


def _crossed(first: _Cells, second: _Cells) -> tuple[np.ndarray, int]:
    width = len(second.labels)
    return first.code.astype(np.int64) * width + second.code, (
        len(first.labels) * width
    )


def _parent_amounts(parent: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-firm amounts the score and the targets use, as float64."""

    def column(name: str) -> np.ndarray:
        return parent[name].to_numpy(np.float64)

    taxes = uk_firm_tax_doubles(parent)
    earnings_above = (
        column("firm_paybill") - column("firm_paybill_below_secondary_threshold")
    ) - float(NIC_SECONDARY_THRESHOLD_WEEKLY * WEEKS_IN_YEAR) * (
        column("firm_employees") - column("firm_employees_below_secondary_threshold")
    )
    return {
        "firms": np.ones(len(parent)),
        "turnover": column("firm_turnover"),
        "employees": column("firm_employees"),
        "paybill": column("firm_paybill"),
        "profit": np.maximum(column("firm_taxable_trading_profit"), 0.0),
        "rateable_value": column("firm_rateable_value"),
        "net_vat": taxes["firm_vat"].astype(np.float64),
        "rd_spend": column("firm_qualifying_rd_expenditure"),
        "nic": np.maximum(NIC_SECONDARY_RATE * earnings_above, 0.0),
        "ea": taxes["employment_allowance"].astype(np.float64),
    }


def _score(
    amounts: Mapping[str, np.ndarray],
    profit: np.ndarray,
    registered: np.ndarray,
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The size score, the always-kept rows and the totals behind them."""

    turnover, paybill, nic = amounts["turnover"], amounts["paybill"], amounts["nic"]
    sizes = {
        name: amounts[name]
        for name in (
            "firms",
            "turnover",
            "employees",
            "paybill",
            "profit",
            "rateable_value",
        )
    }
    sizes["net_vat"] = np.abs(amounts["net_vat"])
    sizes["rd_spend"] = amounts["rd_spend"]
    near_threshold = {
        "turnover_80_110k": (turnover >= 80e3) & (turnover < 110e3),
        "paybill_2_4m": (paybill >= 2e6) & (paybill < 4e6),
        "nic_70_130k": (nic >= 70e3) & (nic < 130e3),
        "profit_40_60k": (profit >= 40e3) & (profit < 60e3),
        "profit_200_300k": (profit >= 200e3) & (profit < 300e3),
        "unregistered_turnover_80_90k": (
            ~registered & (turnover > 80e3) & (turnover <= 90e3)
        ),
    }
    squares = np.zeros(len(weight))
    largest = np.zeros(len(weight))
    totals = {}
    for name, values in (*sizes.items(), *near_threshold.items()):
        weighted = values * weight
        totals[name] = float(weighted.sum())
        if totals[name] <= 0:
            raise ValueError(
                f"UK firm light sample: the parent has no weighted {name}; the "
                "chance of selection needs every total to be positive."
            )
        share = weighted / weighted.sum()
        factor = UK_FIRM_LIGHT_FIRM_TERM if name == "firms" else 1.0
        squares += factor * share * share
        if name in sizes:
            largest = np.maximum(largest, share)
    return np.sqrt(squares), largest >= UK_FIRM_LIGHT_KEEP_SHARE, totals


def _selection_probability(
    score: np.ndarray,
    keep: np.ndarray,
    rows: int,
    floor_cells: tuple[tuple[np.ndarray, int], ...],
) -> np.ndarray:
    """``min(1, c * score * lift)`` summing to ``rows``; kept rows are one.

    ``lift`` raises thin cells to the expected row floor, in up to 12 passes.
    """

    def scaled(base: np.ndarray) -> np.ndarray:
        certain = keep.copy()
        for _ in range(60):
            left = rows - int(certain.sum())
            if left <= 0:
                raise ValueError(
                    f"UK firm light sample: {int(certain.sum())} firms are always "
                    f"kept, so a sample of {rows} rows has no room to draw."
                )
            chance = base * (left / base[~certain].sum())
            new = ~certain & (chance >= UK_FIRM_LIGHT_KEEP_CHANCE)
            if not new.any():
                break
            certain |= new
        return np.where(certain, 1.0, chance)

    lift = np.ones(len(score))
    for _ in range(12):
        probability = scaled(score * lift)
        worst = 1.0
        raise_by = np.ones(len(score))
        for code, n_cells in floor_cells:
            size = np.bincount(code, minlength=n_cells)
            expected = np.bincount(code, weights=probability, minlength=n_cells)
            wanted = np.minimum(UK_FIRM_LIGHT_CELL_FLOOR, size)
            factor = np.where(
                (size > 0) & (expected < wanted * 0.98),
                wanted / np.maximum(expected, 1e-9),
                1.0,
            )
            worst = max(worst, float(factor.max()))
            raise_by = np.maximum(raise_by, factor[code])
        if worst <= 1.02:
            break
        lift *= np.minimum(raise_by, 50)
    return probability


def _target_cells(
    parent: pd.DataFrame, amounts: Mapping[str, np.ndarray], profit: np.ndarray
) -> list[tuple[str, _Cells, str]]:
    """The refit's target families: ``(name, cells, amount)``."""

    registered = parent["vat_registered"].to_numpy(bool)
    in_frame = parent["in_frame"].to_numpy(bool)
    turnover = amounts["turnover"]
    section = _grouped(parent["firm_sic_section"])
    employees = _banded(amounts["employees"], _EMPLOYEE_EDGES)
    ons_employment = _banded(
        parent["ons_employment"].to_numpy(np.float64), _EMPLOYEE_EDGES
    )
    turnover_band = _banded(turnover, _TURNOVER_EDGES)
    fine_turnover = _banded(turnover, _FINE_TURNOVER_EDGES)
    profit_band = _banded(profit, _PROFIT_EDGES)
    fine_profit = _banded(profit, _FINE_PROFIT_EDGES)
    paybill_band = _banded(amounts["paybill"], _PAYBILL_EDGES)
    nic_band = _banded(amounts["nic"], _NIC_EDGES)
    rateable_band = _banded(amounts["rateable_value"], _RATEABLE_VALUE_EDGES)
    division = _grouped(parent["firm_sic_division"])
    all_rows = _Cells(np.zeros(len(parent), dtype=np.int16), ("all",))
    return [
        ("registered_by_turnover", _where(registered, turnover_band), "firms"),
        ("in_frame", _where(in_frame, all_rows), "firms"),
        ("registered_by_division", _where(registered, division), "firms"),
        ("in_frame_by_ons_employment", _where(in_frame, ons_employment), "firms"),
        ("net_vat_by_turnover", turnover_band, "net_vat"),
        ("firms_by_section", section, "firms"),
        ("firms_by_region", _grouped(parent["firm_region"]), "firms"),
        ("firms_by_legal_status", _grouped(parent["ons_legal_status"]), "firms"),
        ("employees_by_section", section, "employees"),
        ("employees_by_employees", employees, "employees"),
        ("paybill_by_section", section, "paybill"),
        ("paybill_by_employees", employees, "paybill"),
        ("turnover_by_turnover", turnover_band, "turnover"),
        ("turnover_by_section", section, "turnover"),
        ("profit_by_section", section, "profit"),
        ("profit_by_profit", profit_band, "profit"),
        ("rateable_value_by_section", section, "rateable_value"),
        ("rateable_value_by_rateable_value", rateable_band, "rateable_value"),
        ("registered_by_fine_turnover", _where(registered, fine_turnover), "firms"),
        ("firms_by_fine_turnover", fine_turnover, "firms"),
        ("net_vat_by_fine_turnover", fine_turnover, "net_vat"),
        ("firms_by_fine_profit", fine_profit, "firms"),
        ("profit_by_fine_profit", fine_profit, "profit"),
        ("firms_by_paybill", paybill_band, "firms"),
        ("paybill_by_paybill", paybill_band, "paybill"),
        ("firms_by_nic", nic_band, "firms"),
        ("nic_by_nic", nic_band, "nic"),
        ("ea_claimants_by_employees", _where(amounts["ea"] > 0, employees), "firms"),
        ("ea_cost_by_employees", employees, "ea"),
    ]


def design_uk_firm_light_sample(
    parent: pd.DataFrame, *, rows: int
) -> UKFirmLightDesign:
    """Chances of selection and refit targets for a sample of ``rows`` firms.

    ``parent`` is an exported firm table with every attribute group the step
    reads (:data:`UK_FIRM_LIGHT_COLUMNS`). It draws nothing.
    """

    missing = [name for name in UK_FIRM_LIGHT_COLUMNS if name not in parent.columns]
    if missing:
        raise ValueError(f"UK firm light sample: the parent table lacks {missing}.")
    if isinstance(rows, bool) or int(rows) != rows or not 0 < rows < len(parent):
        raise ValueError(
            "UK firm light sample: rows must be a whole number between 1 and "
            f"{len(parent) - 1}, got {rows!r}."
        )
    rows = int(rows)
    weight = parent["firm_weight"].to_numpy(np.float64)
    if not np.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError("UK firm light sample: parent weights must be positive.")
    amounts = _parent_amounts(parent)
    profit = parent["firm_taxable_trading_profit"].to_numpy(np.float64)
    registered = parent["vat_registered"].to_numpy(bool)

    score, keep, totals = _score(amounts, profit, registered, weight)
    division = _grouped(parent["firm_sic_division"])
    probability = _selection_probability(
        score,
        keep,
        rows,
        (
            (division.code, len(division.labels)),
            _crossed(
                _grouped(parent["firm_region"]), _grouped(parent["firm_legal_form"])
            ),
            _crossed(
                _grouped(parent["firm_sic_section"]),
                _banded(amounts["employees"], _EMPLOYEE_EDGES),
            ),
        ),
    )
    feasibility = exact_k_design_feasibility(probability, rows, 1.0)
    if not feasibility["feasible"]:
        raise ValueError(
            f"UK firm light sample: no exact draw of {rows} rows exists "
            f"({feasibility['reason']})."
        )

    families = _target_cells(parent, amounts, profit)
    columns = pd.DataFrame(
        {
            "firm_id": parent["firm_id"].to_numpy(),
            **{f"amount_{name}": values for name, values in amounts.items()},
            **{f"cell_{name}": cells.code for name, cells, _ in families},
        }
    )
    frame = uk_firm_frame(columns, weight, kind=WeightKind.CALIBRATED)
    targets, dropped = [], []
    for family, cells, amount in families:
        for code, label in enumerate(cells.labels):
            target = Target(
                name=f"{family}/{label}",
                entity=UK_FIRM_ENTITY,
                measure=f"amount_{amount}",
                filter=in_cell(f"cell_{family}", code),
                source="the parent firm table's own weighted total",
            )
            row = target.constraint_row(frame)
            carried_by = int(np.count_nonzero(row))
            value = float(row @ weight)
            if carried_by < UK_FIRM_LIGHT_MIN_PARENT_ROWS or value == 0:
                if carried_by:
                    dropped.append(
                        {
                            "name": target.name,
                            "value": value,
                            "parent_rows": carried_by,
                        }
                    )
                continue
            targets.append(
                Target(
                    name=target.name,
                    entity=target.entity,
                    measure=target.measure,
                    filter=target.filter,
                    source=target.source,
                    value=value,
                )
            )
    return UKFirmLightDesign(
        parent=parent,
        rows=rows,
        probability=probability,
        score_totals=totals,
        columns=columns,
        targets=tuple(targets),
        dropped_targets=tuple(dropped),
    )


def draw_uk_firm_light_sample(
    design: UKFirmLightDesign, *, seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Draw and refit one sample: its table and its receipt.

    Rows keep the parent's order and columns. ``firm_weight`` is the refitted
    weight; :data:`UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN` and
    :data:`UK_FIRM_LIGHT_PROBABILITY_COLUMN` are added at the end.
    """

    index, selection, probability = select_exact_k(
        design.probability, design.rows, 1.0, seed
    )
    parent_weight = design.parent["firm_weight"].to_numpy(np.float64)[index]
    start = parent_weight / probability
    kept = probability >= 1.0
    if kept.all():
        raise ValueError("UK firm light sample: every drawn firm is always kept.")

    sample_columns = design.columns.iloc[index].reset_index(drop=True)
    problem = compile_uk_firm_targets(
        uk_firm_frame(sample_columns, start, kind=WeightKind.IMPORTANCE),
        design.targets,
    )
    values = problem.target_vector
    size = np.abs(values)
    drawn = np.flatnonzero(~kept)
    movable = problem.matrix[:, drawn]
    remainder = values - problem.matrix[:, np.flatnonzero(kept)] @ start[kept]
    carried = np.asarray(abs(movable) @ start[drawn]) > 0
    uncarried_miss = np.where(carried, 0.0, np.abs(remainder) / size)
    refused = np.flatnonzero(uncarried_miss > UK_FIRM_LIGHT_MAX_UNCARRIED_MISS)
    if refused.size:
        raise ValueError(
            "UK firm light sample: too few rows; no refitted row of seed "
            f"{seed} carries "
            + ", ".join(
                f"{design.targets[i].name} (missed by {uncarried_miss[i]:.1%})"
                for i in refused
            )
            + "."
        )
    solve_rows = np.flatnonzero(carried)
    refitted, _ = solve_constraint_system(
        sparse.diags_array(1.0 / size[solve_rows]) @ movable[solve_rows],
        remainder[solve_rows] / size[solve_rows],
        start[drawn],
        target_loss_scales=np.ones(len(solve_rows)),
        target_loss_cap=UK_FIRM_LIGHT_LOSS_CAP,
        max_weight_ratio=UK_FIRM_LIGHT_MAX_WEIGHT_RATIO,
        epochs=UK_FIRM_LIGHT_EPOCHS,
        learning_rate=UK_FIRM_LIGHT_LEARNING_RATE,
        seed=UK_FIRM_LIGHT_SOLVER_SEED,
    )
    weight = start.copy()
    weight[drawn] = refitted
    estimates = problem.estimates(weight)
    miss = estimates / values - 1.0
    ratio = refitted / start[drawn]

    table = design.parent.iloc[index].reset_index(drop=True)
    table["firm_weight"] = weight
    validate_uk_firm_table(table)
    table[UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN] = parent_weight
    table[UK_FIRM_LIGHT_PROBABILITY_COLUMN] = probability
    receipt = {
        "schema_version": UK_FIRM_LIGHT_RECEIPT_SCHEMA_VERSION,
        "design": {
            "name": UK_FIRM_LIGHT_DESIGN,
            "firm_term": UK_FIRM_LIGHT_FIRM_TERM,
            "keep_share": UK_FIRM_LIGHT_KEEP_SHARE,
            "keep_chance": UK_FIRM_LIGHT_KEEP_CHANCE,
            "cell_floor": UK_FIRM_LIGHT_CELL_FLOOR,
            "min_parent_rows": UK_FIRM_LIGHT_MIN_PARENT_ROWS,
            "max_uncarried_miss": UK_FIRM_LIGHT_MAX_UNCARRIED_MISS,
            "score_totals": dict(design.score_totals),
            "tax_doubles_policyengine_uk_commit": (
                UK_FIRM_TAX_DOUBLES_POLICYENGINE_UK_COMMIT
            ),
        },
        "refit": {
            "max_weight_ratio": UK_FIRM_LIGHT_MAX_WEIGHT_RATIO,
            "epochs": UK_FIRM_LIGHT_EPOCHS,
            "learning_rate": UK_FIRM_LIGHT_LEARNING_RATE,
            "target_loss_cap": UK_FIRM_LIGHT_LOSS_CAP,
            "solver_seed": UK_FIRM_LIGHT_SOLVER_SEED,
        },
        "parent": {
            "rows": len(design.parent),
            "weighted_firms": float(
                design.parent["firm_weight"].to_numpy(np.float64).sum()
            ),
        },
        "seed": int(seed),
        "selection": dict(selection),
        "output": {
            "rows": len(table),
            "columns": [str(column) for column in table.columns],
            "weighted_firms": float(weight.sum()),
            "always_kept_rows": int(kept.sum()),
            "always_kept_weighted_firms": float(weight[kept].sum()),
            "effective_sample_size": float(weight.sum() ** 2 / (weight**2).sum()),
            "largest_weight": float(weight.max()),
            "refit_ratio": {
                "smallest": float(ratio.min()),
                "p01": float(np.quantile(ratio, 0.01)),
                "p99": float(np.quantile(ratio, 0.99)),
                "largest": float(ratio.max()),
                "share_at_cap": float(
                    (ratio >= 0.999 * UK_FIRM_LIGHT_MAX_WEIGHT_RATIO).mean()
                ),
            },
        },
        "targets": [
            {
                "name": target.name,
                "value": float(value),
                "estimate": float(estimate),
                "miss": float(gap),
                "refitted": bool(moves),
            }
            for target, value, estimate, gap, moves in zip(
                design.targets, values, estimates, miss, carried, strict=True
            )
        ],
        "largest_target_miss": float(np.abs(miss).max()),
        "dropped_targets": [dict(entry) for entry in design.dropped_targets],
    }
    return table, receipt


def write_uk_firm_light_sample(
    parent_path: str | Path,
    output_dir: str | Path,
    *,
    rows: int,
    seed: int,
) -> dict[str, Any]:
    """Draw one sample of a saved firm table and write it with its receipt.

    ``parent_path`` is the ``uk_firms.parquet`` of a build. It is read, never
    written. Returns ``table``, ``receipt``, ``table_path`` and
    ``receipt_path``.
    """

    parent_path, output = Path(parent_path), Path(output_dir)
    parent = pd.read_parquet(parent_path, engine="pyarrow")
    validate_uk_firm_table(parent)
    table, receipt = draw_uk_firm_light_sample(
        design_uk_firm_light_sample(parent, rows=rows), seed=seed
    )
    output.mkdir(parents=True, exist_ok=True)
    table_path = output / UK_FIRM_LIGHT_TABLE_FILE
    receipt_path = output / UK_FIRM_LIGHT_RECEIPT_FILE
    table.to_parquet(table_path, index=False, engine="pyarrow")
    receipt["parent"] |= {"file": parent_path.name, "sha256": sha256_file(parent_path)}
    receipt["output"] |= {"file": table_path.name, "sha256": sha256_file(table_path)}
    receipt_path.write_text(
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "table": table,
        "receipt": receipt,
        "table_path": table_path,
        "receipt_path": receipt_path,
    }

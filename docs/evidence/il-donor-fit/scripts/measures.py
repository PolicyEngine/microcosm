"""Household columns for each published total, and support by source household."""

from __future__ import annotations

import json
from functools import cache

import donor
import numpy as np

from microcosm.build.transport.takeup_kernels import (
    apply_cell_support,
    source_cell_diagnostics,
)
from microcosm.build.transport.weight_quality import aggregate_source_weights

AGE_BANDS = [f"{a}-{a + 4}" for a in range(0, 85, 5)] + ["85+"]
CHILD_CELLS = ("1", "2", "3", "4", "5", "6+")
#: New Zealand's release checks. ``reported_cell_support`` has its cell limits.
NZ_CHECKS = (
    donor.HERE.parents[3]
    / "packages/microcosm-build/src/microcosm/build/nz/checks.json"
)
NZ_CELL_FIELDS = (
    "minimum_cell_ess",
    "maximum_contribution_cv",
    "maximum_single_donor_dollar_share",
    "target_minimum_cell_ess",
    "target_maximum_single_donor_dollar_share",
)
MEETS, MISSES, NO_WAGES = "meets", "misses", "no wages: suppressed"
#: The bureau's five family types. No family has two.
FAMILY_TYPES = {
    "couple_no_children": donor.COUPLE,
    "couple_youngest_0_17": donor.COUPLE_MINOR,
    "lone_parent_youngest_0_17": donor.LONE_MINOR,
    "couple_youngest_18_plus": donor.COUPLE_GROWN,
    "lone_parent_youngest_18_plus": donor.LONE_GROWN,
}


def _count_mask(counts: np.ndarray, label: str) -> np.ndarray:
    if label.endswith("+"):
        return counts >= int(label[:-1])
    return counts == int(label)


def household_columns(
    data: dict[str, np.ndarray], wage: np.ndarray, plan: dict
) -> dict[str, np.ndarray]:
    """One column per count or sum in the plan; medians are not sums."""

    n = len(data["hh_source"])

    def people(mask, values=None):
        weights = None if values is None else values[mask]
        return np.bincount(data["p_hh"][mask], weights=weights, minlength=n).astype(
            float
        )

    def families(mask, values=None):
        weights = None if values is None else values[mask]
        return np.bincount(data["u_hh"][mask], weights=weights, minlength=n).astype(
            float
        )

    age, sexes = data["p_age"], {"men": ~data["p_female"], "women": data["p_female"]}
    out: dict[str, np.ndarray] = {}
    for sex, is_sex in sexes.items():
        for band in AGE_BANDS:
            low = 85 if band == "85+" else int(band.split("-")[0])
            high = 200 if band == "85+" else low + 5
            out[f"people.{sex}.{band}"] = people(is_sex & (age >= low) & (age < high))
    size = np.bincount(data["p_hh"], minlength=n)
    for label in ("1", "2", "3", "4", "5", "6", "7+"):
        out[f"households.size.{label}"] = _count_mask(size, label).astype(float)
    children = data["u_children"]
    for label in (*CHILD_CELLS, "6", "7+"):
        out[f"families.children.{label}"] = families(_count_mask(children, label))
    out["families.children_total"] = families(children > 0, children.astype(float))
    for name, kind in FAMILY_TYPES.items():
        out[f"families.type.{name}"] = families(data["u_kind"] == kind)
    for sex, is_sex in sexes.items():
        for row in plan["wage_bands_nis_a_year"]:
            upper = np.inf if row["upper"] is None else row["upper"]
            out[f"employees.{sex}.{row['band']}"] = people(
                is_sex & (wage > row["lower"]) & (wage <= upper)
            )
        out[f"wages.{sex}"] = people(is_sex & (wage > 0), wage)
    own = (data["p_self_usd"] != 0) & (age >= 17)
    out["workers.self_employed"] = people(own)
    out["workers.all_workers"] = people(own | (wage > 0))
    return out


def family_wages(data: dict[str, np.ndarray], wage: np.ndarray) -> dict:
    """Wages and earner counts of the head and partner of each family."""

    n, adult = len(data["u_hh"]), ~data["p_child"]
    unit = data["p_unit"]
    return {
        "wage": np.bincount(unit[adult], weights=wage[adult], minlength=n),
        "earners": np.bincount(unit[adult & (wage > 0)], minlength=n),
    }


def kish(values: np.ndarray) -> float:
    total = values.sum()
    return float(total**2 / np.square(values).sum()) if total > 0 else 0.0


def cell_support(
    source: np.ndarray, column: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    """Counts and effective size with each source household's copies merged."""

    rows = column != 0
    if not rows.any():
        return {
            "rows": 0,
            "source_households": 0,
            "effective_source_households": 0.0,
            "largest_source_share": None,
            "estimate": 0.0,
        }
    merged = aggregate_source_weights((weights * column)[rows], source[rows])
    return {
        "rows": int(rows.sum()),
        "source_households": int(len(merged)),
        "effective_source_households": kish(merged),
        "largest_source_share": float(merged.max() / merged.sum())
        if merged.any()
        else None,
        "estimate": float(merged.sum()),
    }


def wage_diagnostics(
    data: dict[str, np.ndarray],
    family_wage: np.ndarray,
    weights: np.ndarray,
    chosen: np.ndarray,
) -> dict:
    """New Zealand's diagnostics of a cell, with parents' wages as its money.

    A household counts once, at its own weight, however many of its families
    are in the cell. Its wages are the sum over those families.
    """

    n = len(weights)
    homes = np.bincount(data["u_hh"][chosen], minlength=n) > 0
    wages = np.bincount(data["u_hh"][chosen], family_wage[chosen], n)
    if not homes.any():
        return source_cell_diagnostics(weights, wages, data["hh_source"], support=homes)
    return source_cell_diagnostics(
        weights[homes], wages[homes], data["hh_source"][homes]
    )


def cell_masks(
    data: dict[str, np.ndarray], wage: np.ndarray, average: float
) -> dict[tuple[str, str], np.ndarray]:
    """The families in each cell, by children and parents' wages."""

    money = family_wages(data, wage)
    month, earners = money["wage"] / 12, money["earners"]
    out = {}
    for label in (*CHILD_CELLS, "7+"):
        mask = _count_mask(data["u_children"], label)
        parts = {
            "all": mask,
            "no_parent_with_wages": mask & (earners == 0),
            "one_parent_with_wages": mask & (earners == 1),
            "two_parents_with_wages": mask & (earners == 2),
            "parents_wages_up_to_average_wage": mask & (month > 0) & (month <= average),
            "parents_wages_1_to_2_average_wages": mask
            & (month > average)
            & (month <= 2 * average),
            "parents_wages_above_2_average_wages": mask & (month > 2 * average),
            "lone_parent": mask & ~data["u_couple"],
        }
        out |= {(label, name): chosen for name, chosen in parts.items()}
    return out


def family_cells(
    data: dict[str, np.ndarray],
    wage: np.ndarray,
    weights: np.ndarray,
    average: float,
) -> list[dict]:
    """Families by children and parents' wages, with ``average`` NIS a month.

    Each row carries New Zealand's own cell diagnostics under its names, with
    parents' wages in place of its benefit amounts. ``largest_source_share`` is
    ours: the largest source household's share of the cell's families.
    """

    family_wage = family_wages(data, wage)["wage"]
    unit_weight = weights[data["u_hh"]]
    source = data["hh_source"][data["u_hh"]]
    rows, total = [], 0.0
    for (label, name), chosen in cell_masks(data, wage, average).items():
        support = cell_support(source, chosen.astype(float), unit_weight)
        # This one counts a household once for each family.
        support.pop("effective_source_households")
        if name == "all":
            total = unit_weight[chosen].sum()
        rows.append(
            {
                "children": label,
                "cell": name,
                **support,
                **wage_diagnostics(data, family_wage, weights, chosen),
                "share_of_families": float(support["estimate"] / total)
                if total
                else None,
                "mean_parents_wages_nis_a_month": float(
                    np.average(family_wage[chosen] / 12, weights=unit_weight[chosen])
                )
                if support["estimate"]
                else None,
            }
        )
    return rows


@cache
def nz_cell_limits() -> dict:
    """The parameters of New Zealand's own check of a reported cell."""

    checks = json.loads(NZ_CHECKS.read_text())["checks"]
    (check,) = [row for row in checks if row["id"] == "reported_cell_support"]
    return {name: check["parameters"][name] for name in NZ_CELL_FIELDS}


def suppressed(cell: dict) -> bool:
    """Whether New Zealand's own rule suppresses the cell."""

    return apply_cell_support({}, cell, nz_cell_limits())["suppressed"]


def verdict(cells: list[dict], limits: dict) -> str:
    """Whether every version of the cell given meets every limit.

    New Zealand's rule needs 100 effective source households, a contribution
    coefficient of variation of at most 2 and at most one tenth of the money
    from one source household. It also suppresses a cell with no money. We cap
    one source household's share of the families at one tenth as well.
    """

    if all(cell["positive_contributors"] == 0 for cell in cells):
        return NO_WAGES
    share = limits["cell_single_donor_share_max"]
    good = all(
        not suppressed(cell) and cell["largest_source_share"] <= share for cell in cells
    )
    return MEETS if good else MISSES


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def median_wages(
    data: dict[str, np.ndarray], wage: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    earner, person_weight = wage > 0, weights[data["p_hh"]]
    groups = {
        "total": earner,
        "men": earner & ~data["p_female"],
        "women": earner & data["p_female"],
    }
    return {
        f"median_wage.{name}": weighted_median(wage[mask], person_weight[mask]) / 12
        for name, mask in groups.items()
    }


def weight_quality(source: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    merged = aggregate_source_weights(weights, source)
    positive = merged[merged > 0]
    median = float(np.median(positive))
    return {
        "source_households": int(len(merged)),
        "source_household_ess": kish(merged),
        "max_over_positive_median": float(merged.max() / median),
        "p99_over_positive_median": float(np.quantile(positive, 0.99) / median),
        "share_of_source_households_above_5_medians": float(
            (positive > 5 * median).mean()
        ),
        "total_households": float(merged.sum()),
    }

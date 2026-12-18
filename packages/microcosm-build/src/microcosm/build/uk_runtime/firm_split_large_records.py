"""Tier 2 step H1: split heavy large-firm records into records of weight about 1.

Opt-in (``split_large_records``; CLI ``--split-large-records``), off by
default. The sealed text is ``tier2-H1-split-large-records-preregistration.md``
(sha256 ``UK_FIRM_SPLIT_PREREGISTRATION_SHA256``), Fable 5.2's review of
17 Dec 2026 applied. Structure only: no value and no weighted total changes,
and the added records are copies, not new information.

The rule (section 3 of the sealed text):

- It runs on the output of ``to_policyengine_uk_firm_table`` (``firm_weight``
  float64), after every existing step, and on nothing earlier: no existing
  draw ever sees a clone.
- A **parent** is a record with ``in_frame`` true, ``firm_employees`` of 250 or
  more and ``firm_weight`` above 1.5, of any legal status. Every other record
  is left alone.
- A parent of weight w becomes k = floor(w + 0.5) records of weight w / k
  (float64); ``base_weight`` is divided by k the same way. The parent's own
  record stays where it is with its ``firm_id`` (clone 0). Clones 1 to k - 1
  are appended after the last base record, ordered by the parent's
  ``firm_id`` then the clone index, with ``firm_id``s running on from the
  base table's largest.
- ``split_parent_firm_id`` (int64, last column) is the parent's ``firm_id``
  on every clone (clone 0 included) and the record's own elsewhere. Every
  other column of a clone is its parent's, byte for byte, ``source_firm_id``
  and ``source_firm_key`` included.

No random number is drawn. The stops (``UKFirmSplitStopError``; the build
refuses to write a table) are the sealed text's: the H1 flag with T10p-3's
flag off, with a new-tax flag or with any argument outside the allowed list
(``check_uk_firm_split_arguments``); a parent with k < 2; a clone weight
outside [0.75, 1.25]; a ``firm_id`` collision; clone weights (or
``base_weight``) that do not sum back to the parent's within 1e-12 relative
in float64; a split table not unique and ascending in ``firm_id``; a base
table that already has ``split_parent_firm_id``; and any change other than
the four columns the split writes (``check_uk_firm_split_changes``).

Counting (definition 9): any later count of records counts parents (distinct
``split_parent_firm_id``), not clones.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_table import UK_FIRM_SPLIT_PARENT_COLUMN

UK_FIRM_SPLIT_STEP = "tier2-H1"
#: sha256 of the sealed text (``tier2-H1-seal-record.md``).
UK_FIRM_SPLIT_PREREGISTRATION_SHA256 = (
    "11c8c789c1c53a17abd1dca994c466b655718498ee34ed35d6d890728a8fc47d"
)
UK_FIRM_SPLIT_FLAG = "split_large_records"
#: T10p-3's flag; the H1 flag needs it.
UK_FIRM_SPLIT_PAIRING_FLAG = "headcount_turnover_pairing"
UK_FIRM_SPLIT_RECORD_KEY = "uk_firm_split_large_records"
#: Definition 2 and 10: the 250 test is on ``firm_employees``.
UK_FIRM_SPLIT_MIN_EMPLOYEES = 250
#: Definition 2: a parent's weight is above this.
UK_FIRM_SPLIT_MIN_WEIGHT = 1.5
#: Definition 3.
UK_FIRM_SPLIT_ROUNDING = "floor(w + 0.5)"
#: Definition 4: every clone weight lies in this closed range.
UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE = (0.75, 1.25)
#: Stops: clone weights sum back to the parent's within this, relative.
UK_FIRM_SPLIT_SUM_TOLERANCE = 1e-12
#: The columns the split writes; every other column is copied.
UK_FIRM_SPLIT_WRITTEN_COLUMNS = (
    "firm_id",
    "firm_weight",
    "base_weight",
    UK_FIRM_SPLIT_PARENT_COLUMN,
)
#: The columns the rule reads.
UK_FIRM_SPLIT_INPUT_COLUMNS = (
    "firm_id",
    "firm_weight",
    "base_weight",
    "in_frame",
    "firm_employees",
    "ons_legal_status",
    "firm_employee_size_band",
)

#: T10p-3's seven labels, inherited verbatim (section 1 of the sealed text).
UK_FIRM_SPLIT_INHERITED_LABELS = (
    "post hoc: designed after option C was ruled out and after trial figures were seen",
    "base includes a post hoc step (T5-ph, after T5's S3)",
    "does not fix the 1,000+ firms",
    "post hoc: the failing L3 cells of T10p were seen before this rule was written",
    "one attempt",
    "third design; written after T10p failed L3 and T10p-2 failed L2; both "
    "failures were seen",
    "post hoc: the corporation tax miss and both possible repairs were seen on "
    "trial tables first; HMRC's text, not the result, chose between them",
)
#: H1's own two labels (section 1 of the sealed text).
UK_FIRM_SPLIT_OWN_LABELS = (
    "structure only: no value or weighted total changes; the added records are "
    "copies, not new information",
    "post hoc: designed after the new-tax stage 0 stops and the heterogeneity "
    "diagnosis were seen",
)
#: The nine labels, verbatim in every output.
UK_FIRM_SPLIT_LABELS = (*UK_FIRM_SPLIT_INHERITED_LABELS, *UK_FIRM_SPLIT_OWN_LABELS)

#: Scope: with the H1 flag on, only these arguments of
#: ``build_uk_firm_dataset`` may be set. They are the arguments the T10p-3
#: ``step`` builds set (``build`` in
#: ``tools/report_uk_firm_headcount_turnover_pairing.py`` with
#: ``REFERENCE_DIRS`` of ``tools/report_uk_firm_tax_totals_fit.py``), and the
#: H1 flag.
UK_FIRM_SPLIT_ALLOWED_ARGUMENTS = frozenset(
    {
        "processed_dir",
        "attributes_dir",
        "output_dir",
        "rules",
        "config",
        "paybill_dir",
        "employment_allowance",
        "public_sector_dir",
        "profit_dir",
        "rateable_value_dir",
        "pay_distribution_dir",
        "bpe_dir",
        "employment_allowance_takeup_dir",
        "consumption_dir",
        "paybill_anchor_dir",
        "bpe_mid_headcount",
        "out_of_frame_no_employees",
        "rd_tax_credits_dir",
        "sut_industry_dir",
        "sut_input_ratio",
        "legal_status_counts",
        "public_headcount_by_industry_dir",
        "pay_by_size_dir",
        "pay_by_size_post_hoc",
        "headcount_turnover_pairing",
        "profit_net_of_rd_credit",
        UK_FIRM_SPLIT_FLAG,
    }
)
#: Every other argument of ``build_uk_firm_dataset`` at ``57bcef1cf``, named
#: so that a test catches an argument the guard does not name. With the H1
#: flag on, each must be at its default.
UK_FIRM_SPLIT_REFUSED_ARGUMENTS = frozenset(
    {
        "vat_composition_dir",
        "bpe_turnover",
        "bpe_large_headcount",
        "vat_mix_dir",
        "vat_mix",
        "bpe_coverage_dir",
        "bpe_section_tail",
        "vat_bands_exclude_o",
        "bpe_block_turnover_targets",
        "turnover_first",
        "vat_registration_by_sector",
        "abs_check_dir",
        "headcount_coverage",
        "paye_rti_check",
        "rti_section_dir",
        "tax_totals_dir",
    }
)


class UKFirmSplitStopError(ValueError):
    """A sealed stop of step H1: the build writes no table."""


def check_uk_firm_split_arguments(
    arguments: Mapping[str, Any], defaults: Mapping[str, Any]
) -> None:
    """The flag stops of section 3, on the build's arguments.

    Nothing is checked with the H1 flag off. With it on: an argument the
    guard does not name, T10p-3's flag off, or any argument outside
    ``UK_FIRM_SPLIT_ALLOWED_ARGUMENTS`` that is not its default (``is``) raise
    ``UKFirmSplitStopError``. No new-tax flag exists on this branch; any later
    one is outside the list, so it stops.
    """

    if arguments.get(UK_FIRM_SPLIT_FLAG) is not True:
        if arguments.get(UK_FIRM_SPLIT_FLAG) not in (False, None):
            raise UKFirmSplitStopError(f"{UK_FIRM_SPLIT_FLAG} must be a bool.")
        return
    named = UK_FIRM_SPLIT_ALLOWED_ARGUMENTS | UK_FIRM_SPLIT_REFUSED_ARGUMENTS
    unnamed = sorted(set(arguments) - named)
    if unnamed:
        raise UKFirmSplitStopError(
            f"{UK_FIRM_SPLIT_FLAG} meets arguments the guard does not name: {unnamed}."
        )
    if arguments.get(UK_FIRM_SPLIT_PAIRING_FLAG) is not True:
        raise UKFirmSplitStopError(
            f"{UK_FIRM_SPLIT_FLAG} needs {UK_FIRM_SPLIT_PAIRING_FLAG} (T10p-3)."
        )
    outside = sorted(
        name
        for name, value in arguments.items()
        if name not in UK_FIRM_SPLIT_ALLOWED_ARGUMENTS
        and value is not defaults.get(name, object())
    )
    if outside:
        raise UKFirmSplitStopError(
            f"{UK_FIRM_SPLIT_FLAG} cannot be combined with {outside}: they are "
            "outside the allowed list (a new-tax flag among them, or one no "
            "sealed step names)."
        )


def uk_firm_split_parents(table: pd.DataFrame) -> np.ndarray:
    """Definition 2: in frame, ``firm_employees`` of 250 or more, weight above
    1.5."""

    return (
        table["in_frame"].to_numpy(bool)
        & (table["firm_employees"].to_numpy(np.int64) >= UK_FIRM_SPLIT_MIN_EMPLOYEES)
        & (table["firm_weight"].to_numpy(np.float64) > UK_FIRM_SPLIT_MIN_WEIGHT)
    )


def uk_firm_split_counts(weight: np.ndarray) -> np.ndarray:
    """Definition 3: k = floor(w + 0.5), as int64."""

    return np.floor(np.asarray(weight, dtype=np.float64) + 0.5).astype(np.int64)


def _check_base(table: pd.DataFrame) -> None:
    if UK_FIRM_SPLIT_PARENT_COLUMN in table.columns:
        raise UKFirmSplitStopError(
            f"the base table already has {UK_FIRM_SPLIT_PARENT_COLUMN}."
        )
    missing = [c for c in UK_FIRM_SPLIT_INPUT_COLUMNS if c not in table.columns]
    if missing:
        raise UKFirmSplitStopError(f"the base table misses {missing}.")
    for column in ("firm_weight", "base_weight"):
        if table[column].dtype != np.float64:
            raise UKFirmSplitStopError(
                f"{column} is not float64: the split runs on the exported table only."
            )
    if not pd.api.types.is_integer_dtype(table["firm_id"]):
        raise UKFirmSplitStopError("firm_id is not integer.")
    ids = table["firm_id"].to_numpy(np.int64)
    if ids.size and not bool(np.all(np.diff(ids) > 0)):
        raise UKFirmSplitStopError(
            "the base table is not unique and ascending in firm_id."
        )


def _relative_gap(total: np.ndarray, target: np.ndarray) -> np.ndarray:
    """|total - target| / |target|, 0 where both are 0, inf where only the
    target is 0."""

    gap = np.abs(total - target)
    scale = np.abs(target)
    out = np.zeros_like(gap)
    nonzero = scale > 0
    out[nonzero] = gap[nonzero] / scale[nonzero]
    out[~nonzero & (gap > 0)] = np.inf
    return out


def split_uk_firm_large_records(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Section 3 on the exported table: the split table and the receipt record.

    Pure: ``table`` is not changed. Raises ``UKFirmSplitStopError`` on a sealed
    stop.
    """

    _check_base(table)
    n = len(table)
    ids = table["firm_id"].to_numpy(np.int64)
    weight = table["firm_weight"].to_numpy(np.float64)
    base_weight = table["base_weight"].to_numpy(np.float64)
    positions = np.flatnonzero(uk_firm_split_parents(table))
    k = uk_firm_split_counts(weight[positions])
    if np.any(k < 2):
        raise UKFirmSplitStopError("a parent has k < 2.")
    clone_weight = weight[positions] / k
    clone_base_weight = base_weight[positions] / k
    low, high = UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE
    if np.any(clone_weight < low) or np.any(clone_weight > high):
        raise UKFirmSplitStopError(f"a clone weight lies outside [{low}, {high}].")

    extra = np.repeat(positions, k - 1)
    first_new = int(ids.max()) + 1 if n else 1
    new_ids = first_new + np.arange(extra.size, dtype=np.int64)
    firm_id = np.concatenate([ids, new_ids])
    if np.unique(firm_id).size != firm_id.size:
        raise UKFirmSplitStopError("a firm_id collision.")

    new_weight = weight.copy()
    new_weight[positions] = clone_weight
    new_base_weight = base_weight.copy()
    new_base_weight[positions] = clone_base_weight
    parent_id = np.concatenate([ids, ids[extra]])

    split = table.iloc[np.concatenate([np.arange(n), extra])].reset_index(drop=True)
    split = split.assign(
        firm_id=firm_id.astype(table["firm_id"].dtype, copy=False),
        firm_weight=np.concatenate([new_weight, np.repeat(clone_weight, k - 1)]),
        base_weight=np.concatenate(
            [new_base_weight, np.repeat(clone_base_weight, k - 1)]
        ),
    )
    split[UK_FIRM_SPLIT_PARENT_COLUMN] = parent_id.astype(np.int64)

    # Clone weights sum back to the parent's, in float64, clone 0 first.
    group = np.concatenate(
        [np.arange(positions.size), np.repeat(np.arange(positions.size), k - 1)]
    )
    rows = np.concatenate([positions, n + np.arange(extra.size)])
    for column, target in (("firm_weight", weight), ("base_weight", base_weight)):
        values = split[column].to_numpy(np.float64)[rows]
        total = np.bincount(group, weights=values, minlength=positions.size)
        if np.any(
            _relative_gap(total, target[positions]) > UK_FIRM_SPLIT_SUM_TOLERANCE
        ):
            raise UKFirmSplitStopError(
                f"a parent's clone {column} does not sum to its own within "
                f"{UK_FIRM_SPLIT_SUM_TOLERANCE} relative."
            )
    split_ids = split["firm_id"].to_numpy(np.int64)
    if split_ids.size and not bool(np.all(np.diff(split_ids) > 0)):
        raise UKFirmSplitStopError(
            "the split table is not unique and ascending in firm_id."
        )
    check_uk_firm_split_changes(table, split)
    return split, uk_firm_split_record(table, split)


def check_uk_firm_split_changes(base: pd.DataFrame, split: pd.DataFrame) -> None:
    """P2 and P3 as stops: the first N base records keep their order and every
    column but the weights of parents; each appended record is its parent's
    copy but for the four written columns; ``split_parent_firm_id`` is last;
    nothing else differs."""

    n = len(base)
    columns = list(base.columns)
    if list(split.columns) != [*columns, UK_FIRM_SPLIT_PARENT_COLUMN]:
        raise UKFirmSplitStopError(
            f"the split table's columns are not the base's with "
            f"{UK_FIRM_SPLIT_PARENT_COLUMN} last."
        )
    if len(split) < n:
        raise UKFirmSplitStopError("the split table has fewer records than the base.")
    head = split.iloc[:n].reset_index(drop=True)
    base = base.reset_index(drop=True)
    copied = [c for c in columns if c not in UK_FIRM_SPLIT_WRITTEN_COLUMNS]
    if not head[[*copied, "firm_id"]].equals(base[[*copied, "firm_id"]]):
        raise UKFirmSplitStopError("a base record moved or changed.")
    parents = uk_firm_split_parents(base)
    for column in ("firm_weight", "base_weight"):
        same = head[column].to_numpy(np.float64) == base[column].to_numpy(np.float64)
        if not bool(same[~parents].all()):
            raise UKFirmSplitStopError(f"{column} changed on a record not a parent.")
    head_parent = head[UK_FIRM_SPLIT_PARENT_COLUMN].to_numpy(np.int64)
    if not np.array_equal(head_parent, base["firm_id"].to_numpy(np.int64)):
        raise UKFirmSplitStopError(
            f"{UK_FIRM_SPLIT_PARENT_COLUMN} is not the own firm_id on a base record."
        )
    tail = split.iloc[n:].reset_index(drop=True)
    position = pd.Series(np.arange(n), index=base["firm_id"].to_numpy(np.int64))
    pointed = position.reindex(tail[UK_FIRM_SPLIT_PARENT_COLUMN].to_numpy(np.int64))
    if pointed.isna().any() or not bool(parents[pointed.to_numpy(np.int64)].all()):
        raise UKFirmSplitStopError("an appended record does not point to a parent.")
    source = base.iloc[pointed.to_numpy(np.int64)].reset_index(drop=True)
    if not tail[copied].equals(source[copied]):
        raise UKFirmSplitStopError("an appended record is not its parent's copy.")
    tail_weight = tail["firm_weight"].to_numpy(np.float64)
    head_weight = head["firm_weight"].to_numpy(np.float64)
    if not np.array_equal(tail_weight, head_weight[pointed.to_numpy(np.int64)]):
        raise UKFirmSplitStopError("an appended record's weight is not clone 0's.")
    tail_base = tail["base_weight"].to_numpy(np.float64)
    head_base = head["base_weight"].to_numpy(np.float64)
    if not np.array_equal(tail_base, head_base[pointed.to_numpy(np.int64)]):
        raise UKFirmSplitStopError("an appended record's base_weight is not clone 0's.")


def uk_firm_kish(weight: np.ndarray) -> float | None:
    """Kish effective size, (sum w)^2 / sum w^2; None without weight."""

    w = np.asarray(weight, dtype=np.float64)
    square = float(np.dot(w, w))
    return None if square == 0 else float(w.sum()) ** 2 / square


def _large(table: pd.DataFrame) -> np.ndarray:
    return table["in_frame"].to_numpy(bool) & (
        table["firm_employees"].to_numpy(np.int64) >= UK_FIRM_SPLIT_MIN_EMPLOYEES
    )


def _largest(values: np.ndarray) -> float | None:
    return float(values.max()) if values.size else None


def uk_firm_split_record(base: pd.DataFrame, split: pd.DataFrame) -> dict[str, Any]:
    """The receipt's ``uk_firm_split_large_records`` (section 4): the rule's
    constants; parents, clones and records added, by legal status and staff
    band; the clone-weight range; the largest weight at 250+ before and after;
    Kish effective size before and after, whole table and 250+; the labels.
    Nothing by division or region."""

    parents = uk_firm_split_parents(base)
    weight = base["firm_weight"].to_numpy(np.float64)
    k = uk_firm_split_counts(weight[parents])
    clones = split[UK_FIRM_SPLIT_PARENT_COLUMN].to_numpy(np.int64)
    is_clone = np.isin(clones, base["firm_id"].to_numpy(np.int64)[parents])
    clone_weight = split["firm_weight"].to_numpy(np.float64)[is_clone]
    cells = (
        pd.DataFrame(
            {
                "ons_legal_status": base["ons_legal_status"].to_numpy()[parents],
                "firm_employee_size_band": base["firm_employee_size_band"]
                .astype(str)
                .to_numpy()[parents],
                "parents": np.ones(int(parents.sum()), dtype=np.int64),
                "clones": k,
                "records_added": k - 1,
            }
        )
        .groupby(["ons_legal_status", "firm_employee_size_band"], sort=True)
        .sum()
        .reset_index()
    )
    by_cell = [
        {
            "ons_legal_status": int(row.ons_legal_status),
            "firm_employee_size_band": str(row.firm_employee_size_band),
            "parents": int(row.parents),
            "clones": int(row.clones),
            "records_added": int(row.records_added),
        }
        for row in cells.itertuples(index=False)
    ]
    before_large = _large(base)
    after_large = _large(split)
    split_weight = split["firm_weight"].to_numpy(np.float64)
    return {
        "step": UK_FIRM_SPLIT_STEP,
        "preregistration_sha256": UK_FIRM_SPLIT_PREREGISTRATION_SHA256,
        "labels": list(UK_FIRM_SPLIT_LABELS),
        "rule": {
            "min_employees": UK_FIRM_SPLIT_MIN_EMPLOYEES,
            "employees_column": "firm_employees",
            "min_weight_exclusive": UK_FIRM_SPLIT_MIN_WEIGHT,
            "in_frame_only": True,
            "k": UK_FIRM_SPLIT_ROUNDING,
            "clone_weight_range": list(UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE),
            "sum_tolerance_relative": UK_FIRM_SPLIT_SUM_TOLERANCE,
            "ids": (
                "clone 0 keeps the parent's firm_id; clones 1 to k - 1 run on "
                "from the base table's largest firm_id, by parent firm_id then "
                "clone index"
            ),
            "parent_column": UK_FIRM_SPLIT_PARENT_COLUMN,
            "random_draws": 0,
        },
        "base_rows": len(base),
        "split_rows": len(split),
        "base_largest_firm_id": int(base["firm_id"].max()) if len(base) else None,
        "parents": int(parents.sum()),
        "clones": int(k.sum()),
        "records_added": int((k - 1).sum()),
        "by_legal_status_and_size_band": by_cell,
        "clone_weight_range": (
            [float(clone_weight.min()), float(clone_weight.max())]
            if clone_weight.size
            else None
        ),
        "largest_weight_250_plus": {
            "before": _largest(weight[before_large]),
            "after": _largest(split_weight[after_large]),
        },
        "in_frame_records_250_plus": {
            "before": int(before_large.sum()),
            "after": int(after_large.sum()),
        },
        "kish_effective_size": {
            "whole_table": {
                "before": uk_firm_kish(weight),
                "after": uk_firm_kish(split_weight),
            },
            "250_plus": {
                "before": uk_firm_kish(weight[before_large]),
                "after": uk_firm_kish(split_weight[after_large]),
            },
        },
        "note": (
            "Counts in any later line, floor or stop count parents (distinct "
            f"{UK_FIRM_SPLIT_PARENT_COLUMN}), not clones. Every other receipt "
            "record is computed on the table before the split; output describes "
            "the split table written."
        ),
    }


__all__ = [
    "UK_FIRM_SPLIT_ALLOWED_ARGUMENTS",
    "UK_FIRM_SPLIT_CLONE_WEIGHT_RANGE",
    "UK_FIRM_SPLIT_FLAG",
    "UK_FIRM_SPLIT_INHERITED_LABELS",
    "UK_FIRM_SPLIT_INPUT_COLUMNS",
    "UK_FIRM_SPLIT_LABELS",
    "UK_FIRM_SPLIT_MIN_EMPLOYEES",
    "UK_FIRM_SPLIT_MIN_WEIGHT",
    "UK_FIRM_SPLIT_OWN_LABELS",
    "UK_FIRM_SPLIT_PAIRING_FLAG",
    "UK_FIRM_SPLIT_PREREGISTRATION_SHA256",
    "UK_FIRM_SPLIT_RECORD_KEY",
    "UK_FIRM_SPLIT_REFUSED_ARGUMENTS",
    "UK_FIRM_SPLIT_ROUNDING",
    "UK_FIRM_SPLIT_STEP",
    "UK_FIRM_SPLIT_SUM_TOLERANCE",
    "UK_FIRM_SPLIT_WRITTEN_COLUMNS",
    "UKFirmSplitStopError",
    "check_uk_firm_split_arguments",
    "check_uk_firm_split_changes",
    "split_uk_firm_large_records",
    "uk_firm_kish",
    "uk_firm_split_counts",
    "uk_firm_split_parents",
    "uk_firm_split_record",
]

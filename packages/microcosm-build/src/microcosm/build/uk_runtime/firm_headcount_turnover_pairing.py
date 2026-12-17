"""UK firm headcount matched to turnover: tier 2 steps T10p, T10p-2 and T10p-3
(opt-in, post hoc).

Opt-in (``build_uk_firm_dataset(headcount_turnover_pairing=True)``, CLI
``--headcount-turnover-pairing``), status ``assumed``, role **input** (a
post-solve headcount assignment).

The generator draws a firm's headcount from its industry alone, never from its
turnover, so many small-turnover firms carry large headcounts and a paybill
above their turnover. This step gives the headcounts the build already has to
firms in the order of their turnover, with noise, inside each SIC division and
ONS legal status. It is labelled post hoc: it was designed after option C (a
turnover tail before the solve) was ruled out and after trial figures were
seen. It does not fix firms with 1,000 or more employees, because turnover
still stops at GBP 50m.

**The rule.** P is the in-frame rows of legal statuses 1-4. Cells are SIC
division by legal status. Weights are the final weights.

1. *Turnover score.* In a cell, rows are ordered by turnover in pounds (ties by
   a keyed uniform on ``firm_id``); ``q`` is the weighted mid-rank.
2. *Pairing score.* ``z = r Phi^-1(q) + sqrt(1 - r^2) Phi^-1(u)``, ``r = 0.955``
   (November's full-build fit, fixed), ``u`` a second keyed uniform. Rows of
   equal ``z`` keep the order of the first uniform.
3. *Bands.* Upper edges on employment: the ONS edges 4, 9, 19, 49, 99, 249 and
   BPE's employee edges plus the status's assumed working proprietors.
4. *Cuts.* In ``z`` order, the cut for an edge falls at the row boundary just
   below or just above the cell's old weighted count at or below that edge:
   the one that brings the running miss for that status and edge nearer zero
   (ties: the lower). The miss runs over divisions in ascending order and,
   in T10p-2 (the default), is set to 0 for each status whenever that status's
   cell is in a different ONS Table 12 industry group from its previous cell.
   T10p carried it across all divisions. A cut below the previous edge's cut is
   moved up to it, and the miss counts that.
   A band with no firms stays empty. A band that had firms may end with none.
5. *Headcounts.* In a band, the old rows in headcount order give a weighted
   distribution; the new rows, in ``z`` order, each take the mean of their own
   slice of it, rounded down or up to bring the running weighted rounding miss
   for that status and band nearer zero (ties: down).

**The bound (T10p-2).** For one status, group and edge, let W be the largest
row weight of the status in the group, M the running cut miss and F the number
of the group's cells so far in which that edge's cut was copied from an empty
band or moved up with a change that is not exactly 0. Then |M| <= W (1/2 + F)
(``tier2-T10p2-preregistration.md``, section 4a). Exceeding it, up to a slack
of 1e-9 times the group's weight and cells so far, is a stop: it would be a
coding error. A Table 12 band's count miss is M at its upper ONS edge less M at
its lower one, so it is within one row's weight when neither edge is forced in
that group. It is not bounded otherwise, and the 2-row-weight line may fail.
National band counts are sums over groups and are reported, not stopped.

In T10p (``count_carry_reset_per_group=False``), band counts hold to about one
row's weight on made-up data (not proved), and a national miss above two row
weights is a stop. Each cell's band averages hold up to rounding. Staff totals are not
held: they move by the count miss times the average headcount. No weight, row, status, industry, turnover or
input changes, and no row outside P changes.

**Record fields** (``uk_firm_headcount_turnover_pairing``): the labels, the
strength, the salts, ``rows``/``weight`` (P), ``cells``, ``moved_rows`` and
``moved_weight``, ``employees_before``/``employees_after`` (weighted),
``emptied_bands`` and ``emptied_band_weight`` (bands that had firms and ended
with none), ``largest_row_weight``, ``national_band_miss`` (weighted count
change by status and band), ``largest_national_band_miss``, and
``count_carry_reset_per_group``. With the reset, also ``group_carry``: for each
status and group, ``largest_row_weight`` (W), ``largest_abs_miss_over_w`` and,
for each edge, ``forced`` (F), ``forced_beyond_tolerance`` (F counting only
changes above definition 5's tolerance; printed, never used in the stop) and
``miss`` (M at the end of the group).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtri

from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.firm_attributes import industry_group_divisions
from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_ASSUMED_PROPRIETORS,
    UK_FIRM_MID_BAND_STATUSES,
    uk_firm_employees,
)

UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_STATUS = "assumed"
UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_ROLE = "input (post-solve headcount, private)"
UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_LABELS = (
    "post hoc: designed after option C was ruled out and after trial figures were seen",
    "base includes a post hoc step (T5-ph, after T5's S3)",
    "does not fix the 1,000+ firms",
)
#: Labels of T10p-2, the rule with the count carry reset per industry group.
UK_FIRM_T10P2_LABELS = (
    *UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_LABELS,
    "post hoc: the failing L3 cells of T10p were seen before this rule was written",
    "one attempt",
)
#: T10p-3's labels (sealed pre-registration, section 1).
UK_FIRM_T10P3_LABELS = (
    *UK_FIRM_T10P2_LABELS,
    "third design; written after T10p failed L3 and T10p-2 failed L2; both failures were seen",
)
#: Weight on the turnover score. The rank correlation that results is close to it,
#: not equal.
UK_FIRM_PAIRING_STRENGTH = 0.955
UK_FIRM_PAIRING_TIE_SALT = "uk_firm_t10p_ties"
UK_FIRM_PAIRING_SALT = "uk_firm_t10p_pairing"
#: Upper edges of ONS employment bands (employment, proprietors included).
UK_FIRM_PAIRING_ONS_EDGES = (4, 9, 19, 49, 99, 249)
#: Upper edges of BPE employee bands (employees, proprietors excluded).
UK_FIRM_PAIRING_BPE_EDGES = (0, 1, 4, 9, 19, 49, 99, 199, 249, 499, 999)
#: T10p only: a national band count off by more than this many row weights is a stop.
UK_FIRM_PAIRING_STOP_ROW_WEIGHTS = 2.0
#: T10p-2's stop: |M| above W (this + F) plus the slack below.
UK_FIRM_PAIRING_GROUP_BOUND_HALF = 0.5
_STOP_SLACK = 1e-9
_RELATIVE_TOLERANCE = 1e-9


class UKFirmHeadcountTurnoverPairingStopError(ValueError):
    """A pre-registered stop inside the T10p rule."""


def uk_firm_pairing_edges(status: int) -> np.ndarray:
    """The band upper edges (employment) of one legal status."""

    owners = UK_FIRM_ASSUMED_PROPRIETORS[int(status)]
    return np.array(
        sorted(
            {
                *UK_FIRM_PAIRING_ONS_EDGES,
                *(edge + owners for edge in UK_FIRM_PAIRING_BPE_EDGES),
            }
        ),
        dtype=np.int64,
    )


def _check_consecutive_groups(
    divisions: np.ndarray, industry_groups: Iterable[str]
) -> None:
    """Each Table 12 group's divisions must be neighbours in ascending order,
    so that a running miss over divisions is a running miss over groups."""

    group_of = industry_group_divisions(industry_groups)
    present = [int(d) for d in np.unique(divisions)]
    missing = [d for d in present if d not in group_of]
    if missing:
        raise UKFirmHeadcountTurnoverPairingStopError(
            f"SIC divisions with no Table 12 group: {missing}."
        )
    seen: list[str] = []
    for division in present:
        group = group_of[division]
        if not seen or seen[-1] != group:
            if group in seen:
                raise UKFirmHeadcountTurnoverPairingStopError(
                    f"Table 12 group {group!r} has divisions that are not consecutive."
                )
            seen.append(group)


def _cuts(
    cumulative: np.ndarray,
    targets: np.ndarray,
    miss: np.ndarray,
    forced: np.ndarray | None = None,
    forced_beyond_tolerance: np.ndarray | None = None,
) -> np.ndarray:
    """Rows, in score order, at or below each edge; ``miss`` is updated.

    ``cumulative`` starts at 0 and has one entry per row boundary. If given,
    ``forced`` is set True at each edge whose cut was copied from an empty band
    or moved up to the previous cut, with a change to ``miss`` that is not
    exactly 0 (section 4a's cases 3 and 4). ``forced_beyond_tolerance`` is the
    same with a change above definition 5's tolerance, for the report only. It
    never changes a cut.
    """

    rows = len(cumulative) - 1
    total = float(cumulative[-1])
    tolerance = _RELATIVE_TOLERANCE * max(total, 1.0)
    cuts = np.empty(len(targets), dtype=np.int64)
    last_cut, last_target = 0, 0.0
    for k, target in enumerate(targets):
        moved = False
        if target - last_target <= tolerance:  # no firms in the band: stays empty
            cut = last_cut
            moved = True
        elif total - target <= tolerance:  # every firm is at or below the edge
            cut = rows
        else:
            low = int(np.searchsorted(cumulative, target + tolerance, "right")) - 1
            high = low if abs(cumulative[low] - target) <= tolerance else low + 1
            below = abs(miss[k] + cumulative[low] - target)
            above = abs(miss[k] + cumulative[high] - target)
            choice = high if above < below else low
            moved = choice < last_cut
            cut = max(choice, last_cut)
        cuts[k] = cut
        change = cumulative[cut] - target
        miss[k] += change
        if forced is not None and moved and change != 0.0:
            forced[k] = True
        if forced_beyond_tolerance is not None and moved and abs(change) > tolerance:
            forced_beyond_tolerance[k] = True
        last_cut, last_target = cut, float(target)
    return cuts


def _slice_means(
    values: np.ndarray, donor_weight: np.ndarray, receiver_weight: np.ndarray
) -> np.ndarray:
    """Each receiver's mean of its own slice of the donors' weighted quantile
    function. ``values`` ascend; both weights are positive in total."""

    donors = np.concatenate([[0.0], np.cumsum(donor_weight)])
    integral = np.concatenate([[0.0], np.cumsum(donor_weight * values)])
    receivers = np.concatenate([[0.0], np.cumsum(receiver_weight)])
    receivers = receivers * (donors[-1] / receivers[-1])
    receivers[-1] = donors[-1]
    width = np.diff(receivers)
    at = np.interp(receivers, donors, integral)
    point = values[
        np.minimum(
            np.searchsorted(donors[1:], receivers[:-1], side="right"), len(values) - 1
        )
    ]
    positive = width > 0
    mean = np.where(positive, np.diff(at) / np.where(positive, width, 1.0), point)
    # A slice's mean lies between the headcounts at its two ends, so a slice
    # inside one headcount is exactly that headcount, however light the row.
    end = values[
        np.minimum(
            np.searchsorted(donors[1:], receivers[1:], side="left"), len(values) - 1
        )
    ]
    return np.clip(mean, point, np.maximum(point, end))


def _round_running(
    exact: np.ndarray, weight: np.ndarray, miss: float
) -> tuple[np.ndarray, float]:
    """Whole numbers next to ``exact``, keeping the weighted running miss near 0."""

    out = np.empty(len(exact), dtype=np.int64)
    for i, (value, w) in enumerate(zip(exact.tolist(), weight.tolist(), strict=True)):
        nearest = round(value)
        if abs(value - nearest) <= _RELATIVE_TOLERANCE * max(abs(value), 1.0):
            out[i] = nearest
            continue
        down = int(np.floor(value))
        miss_down = miss + w * (down - value)
        miss_up = miss + w * (down + 1 - value)
        if abs(miss_up) < abs(miss_down):
            out[i], miss = down + 1, miss_up
        else:
            out[i], miss = down, miss_down
    return out, miss


def _cuts_preferring_national(
    cumulative: np.ndarray,
    targets: np.ndarray,
    miss: np.ndarray,
    national: np.ndarray,
    half_row_weight: float,
    forced: np.ndarray,
    forced_beyond_tolerance: np.ndarray,
    counts: dict[str, np.ndarray],
) -> np.ndarray:
    """T10p-3's cuts (definition 12); ``miss`` (M) and ``national`` (N) updated.

    Cases 2 and 3 are as in :func:`_cuts`. In case 1:

    - (i) an exact match is the only candidate and is moved up to the previous
      cut if below it (in F when its change is not 0); if the lower boundary is
      below the previous cut, the cut is the upper boundary, which must equal
      the previous cut. It is forced unless it passes the allowed test.
    - (ii) otherwise T10p-2's pick (nearer zero for M, ties lower) is always
      allowed, and the other boundary is allowed if
      ``|M + d| <= max(|M|, W/2) + tol``.
    - (iii) if both are allowed, the one with the smaller ``|N + d|`` is taken
      (strict; ties lower).

    ``counts`` holds int arrays per edge: ``both_allowed``, ``one_allowed``,
    ``national_choice_differs``, ``moved_up_forced`` and
    ``moved_up_not_forced``.
    """

    rows = len(cumulative) - 1
    total = float(cumulative[-1])
    tolerance = _RELATIVE_TOLERANCE * max(total, 1.0)
    cuts = np.empty(len(targets), dtype=np.int64)
    last_cut, last_target = 0, 0.0
    for k, target in enumerate(targets):
        counted = False
        if target - last_target <= tolerance:  # case 3: the band stays empty
            cut = last_cut
            counted = True
        elif total - target <= tolerance:  # case 2: every firm at or below
            cut = rows
        else:
            low = int(np.searchsorted(cumulative, target + tolerance, "right")) - 1
            if abs(cumulative[low] - target) <= tolerance:  # (i) exact match
                cut = max(low, last_cut)
                counted = low < last_cut
            else:
                high = low + 1
                if high < last_cut:
                    raise UKFirmHeadcountTurnoverPairingStopError(
                        "a case 1 upper candidate is below the previous cut."
                    )
                d_low = cumulative[low] - target
                d_high = cumulative[high] - target
                room = max(abs(miss[k]), half_row_weight) + tolerance
                if low < last_cut:  # (i) the cut is the upper boundary
                    cut = high
                    counted = abs(miss[k] + d_high) > room
                    counts["moved_up_forced" if counted else "moved_up_not_forced"][
                        k
                    ] += 1
                else:  # (ii) and (iii)
                    below = abs(miss[k] + d_low)
                    above = abs(miss[k] + d_high)
                    pick = high if above < below else low
                    other = low if pick == high else high
                    if abs(miss[k] + cumulative[other] - target) <= room:
                        counts["both_allowed"][k] += 1
                        n_low = abs(national[k] + d_low)
                        n_high = abs(national[k] + d_high)
                        cut = high if n_high < n_low else low
                        if cut != pick:
                            counts["national_choice_differs"][k] += 1
                    else:
                        counts["one_allowed"][k] += 1
                        cut = pick
        cuts[k] = cut
        change = cumulative[cut] - target
        miss[k] += change
        national[k] += change
        if counted and change != 0.0:
            forced[k] = True
        if counted and abs(change) > tolerance:
            forced_beyond_tolerance[k] = True
        last_cut, last_target = cut, float(target)
    return cuts


_NATIONAL_COUNTS = (
    "both_allowed",
    "one_allowed",
    "national_choice_differs",
    "moved_up_forced",
    "moved_up_not_forced",
)


def uk_firm_headcount_turnover_pairing_assignment(
    firms: pd.DataFrame,
    *,
    industry_groups: Iterable[str],
    seed: int,
    strength: float = UK_FIRM_PAIRING_STRENGTH,
    weight_column: str = "firm_weight",
    employment_column: str = "employment",
    turnover_column: str = "firm_turnover",
    division_column: str = "sic_code",
    id_column: str = "firm_id",
    count_carry_reset_per_group: bool = True,
    national_preference: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """New employment per row (int64, row order) and the record.

    ``count_carry_reset_per_group`` True (the default, T10p-2) sets the running
    cut miss to 0 for each status at each change of industry group and stops on
    section 4a's bound; False is T10p's rule, with its national stop.
    ``national_preference`` True (the default, T10p-3) chooses case 1 cuts by
    definition 12: inside the group's bound, the cut that brings the national
    running miss nearer zero. False with the reset gives T10p-2's rule. The
    reset False with the preference True is refused.

    Pure: ``firms`` is not changed. ``industry_groups`` are ONS Table 12's
    industry group keys. The result does not depend on the order of rows. The
    build passes turnover in pounds, as exported, so that it orders the same
    numbers as the exported table.
    """

    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1].")
    if national_preference and not count_carry_reset_per_group:
        raise ValueError(
            "national_preference needs count_carry_reset_per_group (T10p-3)."
        )
    employment = firms[employment_column].to_numpy(np.float64)
    if (
        not np.all(np.isfinite(employment))
        or np.any(employment != np.round(employment))
        or np.any(employment < 0)
    ):
        raise ValueError("UK firm employment must be non-negative whole numbers.")
    employment = employment.astype(np.int64)
    weight = firms[weight_column].to_numpy(np.float64)
    turnover = firms[turnover_column].to_numpy(np.float64)
    status = firms["ons_legal_status"].to_numpy().astype(np.int64)
    inside = np.isin(status, UK_FIRM_MID_BAND_STATUSES)
    if "in_frame" in firms.columns:
        inside &= firms["in_frame"].to_numpy(bool)
    rows = np.flatnonzero(inside)
    if not np.all(np.isfinite(weight[rows])) or np.any(weight[rows] <= 0):
        raise ValueError("UK firm weights must be positive and finite in scope.")
    if not np.all(np.isfinite(turnover[rows])):
        raise ValueError("UK firm turnover must be finite in scope.")
    division = np.zeros(len(firms), dtype=np.int64)
    division[rows] = (
        firms[division_column].iloc[rows].astype(str).str.strip().astype(int)
    )
    industry_groups = list(industry_groups)
    _check_consecutive_groups(division[rows], industry_groups)
    group_of = industry_group_divisions(industry_groups)

    keys = integer_record_keys(firms[id_column].to_numpy()[rows], label=id_column)
    ties = np.zeros(len(firms))
    noise = np.zeros(len(firms))
    ties[rows] = stable_identity_uniforms(
        keys, seed=int(seed), salt=UK_FIRM_PAIRING_TIE_SALT
    )
    noise[rows] = ndtri(
        np.maximum(
            stable_identity_uniforms(keys, seed=int(seed), salt=UK_FIRM_PAIRING_SALT),
            np.finfo(np.float64).tiny,
        )
    )
    spread = float(np.sqrt(1.0 - strength**2))

    result = employment.copy()
    cells = emptied = 0
    emptied_weight = 0.0
    band_miss: dict[str, dict[str, float]] = {}
    largest_row = float(weight[rows].max()) if rows.size else 0.0
    largest_miss = 0.0
    reset = bool(count_carry_reset_per_group)
    prefer = bool(national_preference)
    group_carry: dict[str, dict[str, Any]] = {}
    national_carry: dict[str, dict[str, Any]] = {}
    for code in UK_FIRM_MID_BAND_STATUSES:
        mine = rows[status[rows] == code]
        if mine.size == 0:
            continue
        edges = uk_firm_pairing_edges(code)
        cut_miss = np.zeros(len(edges))
        national = np.zeros(len(edges))
        counts = {
            name: np.zeros(len(edges), dtype=np.int64) for name in _NATIONAL_COUNTS
        }
        staff_miss = np.zeros(len(edges) + 1)
        mine_group = np.array([group_of[int(d)] for d in division[mine]], dtype=object)
        carry: dict[str, Any] = {}
        group: str | None = None
        for number in np.unique(division[mine]):
            cell = mine[division[mine] == number]
            cells += 1
            if reset and group_of[int(number)] != group:
                group = group_of[int(number)]
                cut_miss[:] = 0.0
                row_weight = float(weight[mine[mine_group == group]].max())
                forced_count = np.zeros(len(edges), dtype=np.int64)
                forced_wide_count = np.zeros(len(edges), dtype=np.int64)
                group_weight, group_cells, worst = 0.0, 0, 0.0
                carry[group] = {"largest_row_weight": row_weight}
            by_turnover = cell[np.lexsort((ties[cell], turnover[cell]))]
            w = weight[by_turnover]
            upper = np.cumsum(w)
            score = ndtri((upper - 0.5 * w) / upper[-1])
            z = strength * score + spread * noise[by_turnover]
            new = by_turnover[np.lexsort((ties[by_turnover], z))]
            old = cell[np.lexsort((ties[cell], employment[cell]))]
            at_or_below = np.searchsorted(employment[old], edges, side="right")
            old_cumulative = np.concatenate([[0.0], np.cumsum(weight[old])])
            new_cumulative = np.concatenate([[0.0], np.cumsum(weight[new])])
            forced = np.zeros(len(edges), dtype=bool)
            forced_wide = np.zeros(len(edges), dtype=bool)
            if prefer:
                cuts = _cuts_preferring_national(
                    new_cumulative,
                    old_cumulative[at_or_below],
                    cut_miss,
                    national,
                    0.5 * row_weight,
                    forced,
                    forced_wide,
                    counts,
                )
            else:
                cuts = _cuts(
                    new_cumulative,
                    old_cumulative[at_or_below],
                    cut_miss,
                    forced,
                    forced_wide,
                )
            if reset:
                forced_count += forced
                forced_wide_count += forced_wide
                group_weight += float(weight[cell].sum())
                group_cells += 1
                bound = row_weight * (
                    UK_FIRM_PAIRING_GROUP_BOUND_HALF + forced_count
                ) + _STOP_SLACK * (group_weight + group_cells)
                if np.any(np.abs(cut_miss) > bound):
                    k = int(np.argmax(np.abs(cut_miss) - bound))
                    raise UKFirmHeadcountTurnoverPairingStopError(
                        f"status {code}, group {group}, edge {int(edges[k])}: the "
                        f"running cut miss {cut_miss[k]:.6g} is above its bound "
                        f"{bound[k]:.6g} (W {row_weight:.6g}, F {forced_count[k]})."
                    )
                worst = max(worst, float(np.abs(cut_miss).max()) / row_weight)
                carry[group] |= {
                    "largest_abs_miss_over_w": worst,
                    "edges": {
                        str(int(edge)): {
                            "forced": int(f),
                            "forced_beyond_tolerance": int(fw),
                            "miss": float(m),
                        }
                        for edge, f, fw, m in zip(
                            edges,
                            forced_count,
                            forced_wide_count,
                            cut_miss,
                            strict=True,
                        )
                    },
                }
            new_at = np.concatenate([[0], cuts, [len(cell)]])
            old_at = np.concatenate([[0], at_or_below, [len(cell)]])
            for k in range(len(edges) + 1):
                take = new[new_at[k] : new_at[k + 1]]
                give = old[old_at[k] : old_at[k + 1]]
                if take.size == 0:
                    if give.size:
                        emptied += 1
                        emptied_weight += float(weight[give].sum())
                    continue
                if give.size == 0:
                    raise UKFirmHeadcountTurnoverPairingStopError(
                        "a firm in P has no donor in its band."
                    )
                exact = _slice_means(
                    employment[give].astype(np.float64), weight[give], weight[take]
                )
                result[take], staff_miss[k] = _round_running(
                    exact, weight[take], float(staff_miss[k])
                )
                low = edges[k - 1] + 1 if k else 0
                high = edges[k] if k < len(edges) else np.iinfo(np.int64).max
                if np.any((result[take] < low) | (result[take] > high)):
                    raise UKFirmHeadcountTurnoverPairingStopError(
                        "a headcount is outside its band."
                    )
        size = len(edges) + 1
        change = np.bincount(
            np.searchsorted(edges, result[mine]), weight[mine], size
        ) - np.bincount(np.searchsorted(edges, employment[mine]), weight[mine], size)
        names = [*(f"<={int(edge)}" for edge in edges), f">{int(edges[-1])}"]
        band_miss[str(code)] = {
            name: float(value) for name, value in zip(names, change, strict=True)
        }
        largest_miss = max(largest_miss, float(np.abs(change).max()))
        if reset:
            group_carry[str(code)] = carry
        if prefer:
            national_carry[str(code)] = {
                str(int(edge)): {
                    "national_miss": float(national[j]),
                    **{name: int(counts[name][j]) for name in _NATIONAL_COUNTS},
                }
                for j, edge in enumerate(edges)
            }
    if not reset and largest_miss > UK_FIRM_PAIRING_STOP_ROW_WEIGHTS * largest_row:
        raise UKFirmHeadcountTurnoverPairingStopError(
            f"a national band count moved by {largest_miss:.3f}, more than "
            f"{UK_FIRM_PAIRING_STOP_ROW_WEIGHTS:g} times the largest row weight "
            f"{largest_row:.3f}."
        )
    if not np.array_equal(result[~inside], employment[~inside]):
        raise UKFirmHeadcountTurnoverPairingStopError("a row outside P changed.")

    moved = result != employment
    before = uk_firm_employees(status[rows], employment[rows])
    after = uk_firm_employees(status[rows], result[rows])
    record: dict[str, Any] = {
        "status": UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_STATUS,
        "role": UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_ROLE,
        "labels": list(
            UK_FIRM_T10P3_LABELS
            if prefer
            else UK_FIRM_T10P2_LABELS
            if reset
            else UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_LABELS
        ),
        "count_carry_reset_per_group": reset,
        "national_preference": prefer,
        "strength": float(strength),
        "seed": int(seed),
        "salts": [UK_FIRM_PAIRING_TIE_SALT, UK_FIRM_PAIRING_SALT],
        "rows": int(rows.size),
        "weight": float(weight[rows].sum()),
        "cells": int(cells),
        "moved_rows": int(moved.sum()),
        "moved_weight": float(weight[moved].sum()),
        "employees_before": float(np.dot(weight[rows], before)),
        "employees_after": float(np.dot(weight[rows], after)),
        "emptied_bands": int(emptied),
        "emptied_band_weight": float(emptied_weight),
        "largest_row_weight": largest_row,
        "national_band_miss": band_miss,
        "largest_national_band_miss": largest_miss,
        "weights": "unchanged",
        "outside_p": "unchanged",
    }
    if reset:
        record["group_carry"] = group_carry
    if prefer:
        record["national_carry"] = national_carry
    return result, record


def apply_uk_firm_headcount_turnover_pairing(
    firms: pd.DataFrame,
    *,
    industry_groups: Iterable[str],
    seed: int,
    employment_column: str = "employment",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A copy of ``firms`` with the matched employment, and the record.

    ``firms`` holds ``annual_turnover_k``; it is ordered in pounds."""

    result, record = uk_firm_headcount_turnover_pairing_assignment(
        firms.assign(
            firm_turnover=firms["annual_turnover_k"].to_numpy(np.float64) * 1000.0
        ),
        industry_groups=industry_groups,
        seed=seed,
        employment_column=employment_column,
    )
    out = firms.copy()
    out[employment_column] = result.astype(out[employment_column].dtype)
    return out, record

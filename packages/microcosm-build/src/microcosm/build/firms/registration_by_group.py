"""Registration propensity by band and group, and the draw that follows it.

:mod:`microcosm.build.firms.registration` gives every frame firm in a band the
same registration propensity: the band's registered count over its frame
mass. When the tax administration also publishes registered traders by group
(by sector, say), one propensity per band ignores that some groups register
far less than others. This module sets the propensity by band **and** group,
before the solve, from the two published counts, and draws the registered
flag after the solve cell by cell so the file agrees with the propensity the
solve saw.

The propensity of a frame firm in band ``b`` and group ``g`` is
``min(1, a[b] * k[g])``, with the factors found by two-way raking with a cap
at 1 on base weights:

- Rows outside the frame keep propensity 1 and count toward their group. A
  group's net count is its published count less their base weight.
- A group whose net count exceeds its frame mass is *capped*: its frame rows
  get propensity 1, and the traders it cannot hold are taken off the bands in
  proportion to its own frame mass by band. Traders of groups with no frame
  row are taken off the bands pro rata to the band counts. So group totals
  hold at base weights and the band totals give by the stated shortfall.
- Every other group's base-weighted registered mass equals its net count,
  and every band's equals its reduced count, to the tolerance.

Each raking update is solved exactly: ``sum_j m_j * min(1, s * f_j)`` is
piecewise linear and non-decreasing in ``s``, so the root is read from its
breakpoints, not searched for.

The module is country-neutral, like :mod:`~microcosm.build.firms.registration`,
whose spec, checks and weighted selection it reuses. It imports no engine and
no torch.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._arrays import as_1d
from .registration import (
    RegistrationSpec,
    _band_indices,
    _check_out_of_frame_bands,
    _counts,
    select_to_weighted_target,
)

__all__ = [
    "assign_scope_and_registration_by_group",
    "registration_propensity_by_group",
    "solve_capped_scale",
]


def solve_capped_scale(
    mass: np.ndarray, factors: np.ndarray, targets: np.ndarray, *, what: str
) -> np.ndarray:
    """For each row ``i``, the ``s_i`` with ``sum_j mass[i, j] * min(1, s_i * factors[j]) = targets[i]``.

    The left side is piecewise linear and non-decreasing in ``s_i``, with
    breakpoints at ``1 / factors[j]``, so each root is exact. A zero target
    gives ``s_i = 0``. A target at the left side's maximum (every cell with a
    positive factor at the cap) gives the last breakpoint. A target above that
    maximum, by more than 1e-12 relative, raises ``ValueError``.

    Args:
        mass: Non-negative float array, shape ``(m, n)``.
        factors: Non-negative float array, shape ``(n,)``.
        targets: Non-negative float array, shape ``(m,)``.
        what: Names the rows in an error message.

    Returns:
        Float64 array, shape ``(m,)``.
    """

    mass = np.asarray(mass, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    m = mass.shape[0]
    out = np.zeros(m, dtype=np.float64)
    positive = factors > 0
    if not positive.any():
        if np.any(targets > 0):
            raise ValueError(f"{what}: a positive target with every factor at zero")
        return out
    order = np.flatnonzero(positive)[np.argsort(-factors[positive], kind="stable")]
    f = factors[order]  # descending
    w = mass[:, order]  # (m, p)
    breaks = 1.0 / f  # ascending
    capped_before = np.cumsum(w, axis=1) - w  # mass of cells capped before j
    slope_from = np.cumsum((w * f)[:, ::-1], axis=1)[:, ::-1]  # sum over l >= j
    at_break = capped_before + breaks[None, :] * slope_from  # value at breaks[j]
    maximum = w.sum(axis=1)
    if np.any(targets < 0):
        i = int(np.flatnonzero(targets < 0)[0])
        raise ValueError(f"{what}: negative target {targets[i]!r} in row {i}")
    over = targets > maximum * (1.0 + 1e-12)
    if over.any():
        i = int(np.flatnonzero(over)[0])
        raise ValueError(
            f"{what}: row {i} cannot reach its target {targets[i]!r} with every "
            f"cell at the cap (most {maximum[i]!r})"
        )
    full = (targets > 0) & (targets >= maximum)
    inner = (targets > 0) & ~full
    out[full] = breaks[-1]
    if inner.any():
        rows = np.flatnonzero(inner)
        t = targets[rows]
        j = np.sum(at_break[rows] < t[:, None], axis=1)
        out[rows] = (t - capped_before[rows, j]) / slope_from[rows, j]
    return out


def _relative_miss(estimate: np.ndarray, target: np.ndarray) -> np.ndarray:
    miss = np.abs(estimate - target)
    scale = np.where(target > 0, target, 1.0)
    return np.where(target > 0, miss / scale, np.where(miss > 0, np.inf, 0.0))


def registration_propensity_by_group(
    spec: RegistrationSpec,
    band_idx: np.ndarray,
    group_idx: np.ndarray,
    frame_mask: np.ndarray,
    base_weights: np.ndarray,
    registered_counts: np.ndarray,
    group_counts: np.ndarray,
    *,
    tolerance: float = 1e-9,
    max_sweeps: int = 10_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Each row's registration propensity by band and group, with a record.

    Bands are the spec's bands that are not ``"excluded"``; frame rows in an
    excluded band get 0 and rows outside the frame get 1, as in
    :func:`~microcosm.build.firms.registration.registration_propensity`.

    Steps (all on base weights, float64):

    1. ``F[g, b]``: frame mass of group ``g`` in band ``b``; ``F[g]`` its sum
       over bands. ``O[g]``: weight of rows outside the frame in ``g``.
       Net count ``n[g] = group_counts[g] - O[g]``.
    2. Set Z: groups with no frame mass. Set C (capped): ``n[g] > F[g]``.
       The rest is set U; a group in U with ``n[g] <= 0`` has target 0, and
       those with ``n[g] < 0`` form set N, with surplus ``s = sum_N -n[g]``.
    3. Band targets ``c[b] = H[b] - sum_C (n[g] - F[g]) * F[g, b] / F[g]
       - z * H[b] / sum_b H[b] + s * H[b] / sum_b H[b]``, with ``H`` the
       registered counts of the bands and ``z`` the net count of set Z
       (set N: T9a pre-code amendment 1). The identity
       ``sum_U r[g] + sum_C F[g] = sum_b c[b]`` is checked to ``tolerance``.
    4. Capped groups: propensity 1 in every band. Groups in U:
       ``min(1, a[b] * k[g])``, starting from ``a[b] = min(1, H[b] / F[b])``
       and ``k[g] = 1``, by sweeps of exact updates (every ``k``, then every
       ``a``) until every group and band total of U is within ``tolerance``
       relative of its target.

    Raises ``ValueError`` (nothing is loosened) when: the identity fails; a
    band target for U is negative or above U's frame mass in the band; a
    group or band cannot reach its target with every cell at the cap; the
    raking has not converged after ``max_sweeps``; a value is not finite.

    Args:
        spec: The bands and their roles.
        band_idx: Integer array, shape ``(n,)``: each row's band.
        group_idx: Integer array, shape ``(n,)``: each row's group, in
            ``[0, len(group_counts))``.
        frame_mask: Boolean array, shape ``(n,)``: True for frame rows.
        base_weights: Float array, shape ``(n,)``: each row's base weight.
        registered_counts: Float array, shape ``(spec.n_bands,)``.
        group_counts: Float array, shape ``(n_groups,)``: published registered
            traders by group, on the same universe as the band counts.
        tolerance: Relative tolerance on every total.
        max_sweeps: The most raking sweeps.

    Returns:
        ``(propensity, record)``: a float64 array of shape ``(n,)`` in
        ``[0, 1]``, and a dict of every input total, factor and set.
    """

    bands = _band_indices(spec, band_idx)
    n = len(bands)
    frame = as_1d("frame_mask", frame_mask, n).astype(bool)
    weights = as_1d("base_weights", base_weights, n).astype(np.float64)
    counts = _counts(spec, registered_counts)
    totals = as_1d("group_counts", group_counts).astype(np.float64)
    if not np.all(np.isfinite(totals)) or np.any(totals < 0):
        raise ValueError("group_counts must hold finite, non-negative counts")
    n_groups = len(totals)
    groups = as_1d("group_idx", group_idx, n)
    if not np.issubdtype(groups.dtype, np.integer):
        raise TypeError("group_idx must be an integer array")
    if groups.size and (groups.min() < 0 or groups.max() >= n_groups):
        raise ValueError(f"group_idx values must lie in [0, {n_groups - 1}]")
    groups = groups.astype(np.int64)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("base_weights must be finite and non-negative")
    _check_out_of_frame_bands(spec, bands, frame)

    live = np.asarray(
        [r != "excluded" for r in spec.band_roles], dtype=bool
    )  # bands that carry a propensity
    live_bands = np.flatnonzero(live)
    col = np.full(spec.n_bands, -1, dtype=np.int64)
    col[live_bands] = np.arange(len(live_bands))
    in_live = frame & live[bands]

    cell_mass = np.zeros((n_groups, len(live_bands)), dtype=np.float64)
    np.add.at(cell_mass, (groups[in_live], col[bands[in_live]]), weights[in_live])
    frame_mass = cell_mass.sum(axis=1)
    outside = np.bincount(groups[~frame], weights=weights[~frame], minlength=n_groups)
    net = totals - outside
    band_counts = counts[live_bands]

    in_z = frame_mass <= 0
    in_c = ~in_z & (net > frame_mass)
    in_u = ~in_z & ~in_c
    in_n = in_u & (net < 0)
    row_target = np.where(in_u, np.maximum(net, 0.0), 0.0)
    z = float(net[in_z].sum())
    surplus = float(-net[in_n].sum())
    excess = np.where(in_c, net - frame_mass, 0.0)
    share = np.zeros_like(cell_mass)
    share[~in_z] = cell_mass[~in_z] / frame_mass[~in_z, None]
    shortfall = (excess[:, None] * share).sum(axis=0)
    band_total = float(band_counts.sum())
    pro_rata = band_counts / band_total if band_total > 0 else 0.0 * band_counts
    z_part = z * pro_rata
    n_part = surplus * pro_rata
    col_target = band_counts - shortfall - z_part + n_part

    lhs = float(row_target[in_u].sum() + frame_mass[in_c].sum())
    rhs = float(col_target.sum())
    if abs(lhs - rhs) > tolerance * max(abs(rhs), 1.0):
        raise ValueError(
            f"group and band targets do not share a total: groups {lhs!r}, "
            f"bands {rhs!r} (rows outside the frame must carry the excluded "
            "bands' count, and the group counts the bands' universe)"
        )

    u_mass = cell_mass[in_u]
    u_col_target = col_target - cell_mass[in_c].sum(axis=0)
    u_col_room = u_mass.sum(axis=0)
    bad = (u_col_target < -tolerance * np.maximum(np.abs(col_target), 1.0)) | (
        u_col_target > u_col_room * (1.0 + 1e-12)
    )
    if bad.any():
        labels = [spec.band_labels[live_bands[j]] for j in np.flatnonzero(bad)]
        raise ValueError(
            f"band targets for the uncapped groups are negative or above their "
            f"frame mass in {labels}"
        )
    u_col_target = np.clip(u_col_target, 0.0, None)
    u_row_target = row_target[in_u]

    band_frame = cell_mass.sum(axis=0)
    a = np.where(
        band_frame > 0,
        np.minimum(1.0, band_counts / np.where(band_frame > 0, band_frame, 1.0)),
        0.0,
    )
    k = np.ones(int(in_u.sum()), dtype=np.float64)
    sweeps = 0
    row_miss = col_miss = np.inf
    while sweeps < max_sweeps:
        sweeps += 1
        k = solve_capped_scale(u_mass, a, u_row_target, what="group")
        a = solve_capped_scale(u_mass.T, k, u_col_target, what="band")
        p = np.minimum(1.0, a[None, :] * k[:, None])
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(k))):
            raise ValueError("the raking produced a value that is not finite")
        filled = u_mass * p
        row_miss = float(
            _relative_miss(filled.sum(axis=1), u_row_target).max(initial=0.0)
        )
        col_miss = float(
            _relative_miss(filled.sum(axis=0), u_col_target).max(initial=0.0)
        )
        if row_miss <= tolerance and col_miss <= tolerance:
            break
    else:
        raise ValueError(
            f"the raking did not converge in {max_sweeps} sweeps "
            f"(largest group miss {row_miss!r}, band miss {col_miss!r})"
        )

    cell_p = np.zeros_like(cell_mass)
    cell_p[in_c] = 1.0
    cell_p[in_u] = np.minimum(1.0, a[None, :] * k[:, None])
    group_k = np.full(n_groups, np.nan)
    group_k[in_u] = k
    group_k[in_c] = np.inf

    propensity = np.where(frame, 0.0, 1.0)
    propensity[in_live] = cell_p[groups[in_live], col[bands[in_live]]]
    registered_mass = cell_mass * cell_p

    record: dict[str, Any] = {
        "bands": [spec.band_labels[b] for b in live_bands],
        "band_count": band_counts.tolist(),
        "band_target": col_target.tolist(),
        "band_shortfall": (band_counts - col_target).tolist(),
        "band_factor": a.tolist(),
        "band_registered_mass": registered_mass.sum(axis=0).tolist(),
        "group_count": totals.tolist(),
        "group_outside_frame": outside.tolist(),
        "group_net": net.tolist(),
        "group_frame_mass": frame_mass.tolist(),
        "group_factor": [None if not np.isfinite(x) else float(x) for x in group_k],
        "group_capped": in_c.tolist(),
        "group_no_frame": in_z.tolist(),
        "group_negative_net": in_n.tolist(),
        "group_registered_mass": registered_mass.sum(axis=1).tolist(),
        "capped_excess": float(excess.sum()),
        "no_frame_count": z,
        "negative_net_surplus": surplus,
        "band_negative_net_term": n_part.tolist(),
        "sweeps": sweeps,
        "largest_group_miss": row_miss,
        "largest_band_miss": col_miss,
        "tolerance": tolerance,
        "base_registered_frame_mass": float(registered_mass.sum()),
    }
    return propensity.astype(np.float64), record


def assign_scope_and_registration_by_group(
    spec: RegistrationSpec,
    band_idx: np.ndarray,
    group_idx: np.ndarray,
    frame_mask: np.ndarray,
    weights: np.ndarray,
    registered_counts: np.ndarray,
    propensity: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Scope and registration flags drawn by band x group cell.

    Rows outside the frame are in scope and registered; frame rows in an
    ``"excluded"`` band are neither; band roles otherwise act as in
    :func:`~microcosm.build.firms.registration.assign_scope_and_registration`.
    In each band that is not excluded:

    1. For group ``g``: ``W[g]`` is the cell's frame weight and ``S[g]`` its
       weight times propensity.
    2. Cell target ``t[g] = min(W[g], lam * S[g])``, with one ``lam`` chosen
       exactly so the targets sum to the band's registered count. If the
       band's frame weight is below the count, every target is ``W[g]``. If
       the count lies between the weight of the cells with ``S > 0`` and the
       band's weight, ``ValueError`` is raised.
    3. Groups in ascending index order. In each cell rows are selected in
       random order until the band's selected weight reaches the running sum
       of targets (``select_to_weighted_target`` on the gap).

    So at every cell boundary the band's selected weight lies in
    ``[running target, running target + w)`` for the band's heaviest row
    weight ``w``, and the band's registered weight in ``[count, count + w)``.

    One ``np.random.default_rng(seed)`` draws one permutation per cell with
    rows and a positive gap, in band order then group order.

    Returns:
        ``(scope, registered, record)``.
    """

    bands = _band_indices(spec, band_idx)
    n = len(bands)
    frame = as_1d("frame_mask", frame_mask, n).astype(bool)
    row_weights = as_1d("weights", weights, n).astype(np.float64)
    counts = _counts(spec, registered_counts)
    prop = as_1d("propensity", propensity, n).astype(np.float64)
    if not np.all(np.isfinite(prop)) or np.any(prop < 0) or np.any(prop > 1):
        raise ValueError("propensity must lie in [0, 1]")
    groups = as_1d("group_idx", group_idx, n)
    if not np.issubdtype(groups.dtype, np.integer):
        raise TypeError("group_idx must be an integer array")
    groups = groups.astype(np.int64)
    if groups.size and groups.min() < 0:
        raise ValueError("group_idx values must be non-negative")
    _check_out_of_frame_bands(spec, bands, frame)
    rng = np.random.default_rng(int(seed))
    n_groups = int(groups.max()) + 1 if groups.size else 0

    scope = np.zeros(n, dtype=bool)
    registered = np.zeros(n, dtype=bool)
    scope[~frame] = True
    registered[~frame] = True

    band_records: dict[str, Any] = {}
    for band, role in enumerate(spec.band_roles):
        if role == "excluded":
            continue
        in_band = frame & (bands == band)
        if role == "registrable":
            scope[in_band] = True
        rows = np.flatnonzero(in_band)
        cell_w = np.bincount(
            groups[rows], weights=row_weights[rows], minlength=n_groups
        )
        cell_s = np.bincount(
            groups[rows], weights=row_weights[rows] * prop[rows], minlength=n_groups
        )
        count = float(counts[band])
        band_weight = float(cell_w.sum())
        if count <= 0:
            lam = 0.0
            cell_t = np.zeros(n_groups)
        elif band_weight <= count:
            lam = np.inf
            cell_t = cell_w.copy()
        else:
            has = cell_w > 0
            ratio = np.zeros(n_groups)
            ratio[has] = cell_s[has] / cell_w[has]
            lam = float(
                solve_capped_scale(
                    cell_w[None, :],
                    ratio,
                    np.asarray([count]),
                    what=f"band {spec.band_labels[band]}",
                )[0]
            )
            cell_t = np.minimum(cell_w, lam * cell_s)
        heaviest = float(row_weights[rows].max()) if len(rows) else 0.0
        running_target = 0.0
        selected = 0.0
        worst_over = 0.0
        worst_under = 0.0
        for g in range(n_groups):
            running_target += float(cell_t[g])
            cell_rows = rows[groups[rows] == g]
            if len(cell_rows) == 0:
                continue
            chosen = select_to_weighted_target(
                cell_rows, row_weights, running_target - selected, rng
            )
            scope[chosen] = True
            registered[chosen] = True
            selected += float(row_weights[chosen].sum())
            worst_over = max(worst_over, selected - running_target)
            worst_under = min(worst_under, selected - running_target)
        band_records[spec.band_labels[band]] = {
            "count": count,
            "lambda": lam,
            "registered_weight": selected,
            "frame_weight": band_weight,
            "heaviest_row_weight": heaviest,
            "cells_at_whole_weight": int(np.sum((cell_w > 0) & (cell_t >= cell_w))),
            "cells_with_rows": int(np.sum(cell_w > 0)),
            "cell_target_sum": float(cell_t.sum()),
            "largest_overshoot_at_boundary": worst_over,
            "largest_undershoot_at_boundary": worst_under,
        }

    return scope, registered, {"bands": band_records}

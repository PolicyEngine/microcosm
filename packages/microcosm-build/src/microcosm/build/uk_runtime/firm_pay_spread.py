"""Pay spread in micro employers and the single-director draw (tier 2 step T5b).

Opt-in, on top of T5-ph's pay by employer size (``firm_pay_by_size.py``,
post hoc, after the pre-registered T5's stop S3): **its base includes a post
hoc step.** Two parts, one flag (``pay_spread_lambda``):

Part A, the spread (``uk_firm_pay_spread_factors``). Set M is every row that
is not a central or local government row (ONS legal status 5 or 6) and has 1
to 9 employees. For a row f in M with curve key c (its SIC section if the held
ASHE 2025 Table 4.7a percentile fixture publishes any percentile for it, else
``ALL``):

- Q_c(u), u in [0, 1], is piecewise linear through (0, 0 pounds) and the
  published percentiles, and flat above the highest published one;
- mu_c is its exact integral (trapezoids), and q_c(u) = Q_c(u) / mu_c, so the
  mean of q is 1;
- u_f is a keyed uniform (``stable_identity_uniforms`` on ``firm_id``, salt
  ``UK_FIRM_T5B_SPREAD_SALT``, the build seed);
- m_f = 1 + lam (q_c(u_f) - 1), with lam in [0, 1], rule F's one scalar;
- the new paybill is P_f x m_f x c_g, where c_g makes each pay-level group's
  weighted paybill over M unchanged (the group rule is T5's
  ``uk_firm_pay_by_size_groups``).

lam = 0 returns the paybill array unchanged, bit for bit. Rows outside M are
never touched, so each group's paybill, each size band's, the total and the
guard are unchanged.

Part B, the single-director draw (``uk_firm_single_director_draw``). Every
row the rule flags single-director (a company, status 1, with employment 1)
keeps the flag with probability ``UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE`` (0.9,
an assumption: no held source gives the share), by a keyed uniform (salt
``UK_FIRM_T5B_SINGLE_DIRECTOR_SALT``). A flag only ever switches from true to
false. Share 1 returns the flag array unchanged.

lam is closed on HMRC's 2024-25 Employment Allowance cost by the step's report
tool, so EA cost is in-sample from T5b on.

Record count fields (read by key; never subtract one from another):

- ``groups[g].m_rows``: M rows in group g; ``m_weight``: their summed weight;
  ``m_employees``: their weighted employees; ``paybill_before`` and
  ``paybill_after``: their weighted paybill; ``residual``: after / before - 1;
- ``changed_rows``: M rows whose new paybill differs from the old;
- ``m_min`` / ``m_max`` / ``factor_min`` / ``factor_max`` (factor = m x c_g)
  and their ``*_firm_id``: extreme-row ids, the smallest ``firm_id`` among
  exact ties;
- ``m_rows``: all M rows; ``u_rows``: status 5-6 rows (untouched);
- ``single_director.candidate_rows`` / ``candidate_weight``: rows flagged by the
  rule before the draw; ``drawn_rows`` / ``drawn_weight``: candidates that
  keep the flag; ``switched_off_rows`` / ``switched_off_weight``: candidates
  whose flag the draw turns off; ``draw``: ``"applied"`` (share below 1) or
  ``"none"`` (share 1, the identity); ``switched_off_ids_sha256``: sha256 of
  the switched-off rows' sorted ``firm_id``s, comma-joined ASCII.

The export check (``firm_table.validate_uk_firm_table``) takes the draw record
as ``single_director_draw`` when ``draw`` is ``"applied"``: the exported flag
must then be the rule minus exactly those rows. ``single_director_draw_for_export``
gives the argument.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.firm_pay_by_size import uk_firm_pay_by_size_groups
from microcosm.build.uk_runtime.firm_pay_distribution import (
    UK_FIRM_PAY_DISTRIBUTION_ALL_EMPLOYEES,
    UK_FIRM_PAY_DISTRIBUTION_FILE,
    UKFirmPayDistributionSource,
)
from microcosm.build.uk_runtime.firm_paybill import UKFirmPaybillSource
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_SIC_SECTIONS,
    uk_firm_sic_sections,
)

__all__ = [
    "UK_FIRM_PAY_SPREAD_BASE",
    "UK_FIRM_PAY_SPREAD_EA_COST",
    "UK_FIRM_PAY_SPREAD_METHOD",
    "UK_FIRM_PAY_SPREAD_ROLE",
    "UK_FIRM_PAY_SPREAD_STATUS",
    "UK_FIRM_T5B_MICRO_MAX_EMPLOYEES",
    "UK_FIRM_T5B_SINGLE_DIRECTOR_SALT",
    "UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE",
    "UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE_STATUS",
    "UK_FIRM_T5B_SPREAD_SALT",
    "UKFirmPaySpreadCurve",
    "apply_uk_firm_pay_spread",
    "draw_uk_firm_single_director",
    "uk_firm_pay_spread_curve_keys",
    "uk_firm_pay_spread_curves",
    "uk_firm_pay_spread_factors",
    "uk_firm_pay_spread_micro_mask",
    "uk_firm_pay_spread_published_means",
    "uk_firm_pay_spread_q",
    "single_director_draw_for_export",
    "uk_firm_single_director_draw",
    "uk_firm_single_director_switched_off_sha256",
]

#: The assumed share of one-employee companies whose employee is a director.
UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE = 0.9
UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE_STATUS = (
    "assumed (no held source gives the share; never closed on EA cost)"
)
UK_FIRM_T5B_SPREAD_SALT = "uk_firm_t5b_pay_spread"
UK_FIRM_T5B_SINGLE_DIRECTOR_SALT = "uk_firm_t5b_single_director"
#: Set M's largest employee count (HMRC's 1-9 Employment Allowance band).
UK_FIRM_T5B_MICRO_MAX_EMPLOYEES = 9
UK_FIRM_PAY_SPREAD_STATUS = "assumed"
UK_FIRM_PAY_SPREAD_ROLE = "input (post-solve pay spread and single-director draw)"
UK_FIRM_PAY_SPREAD_BASE = "includes a post hoc step (T5-ph, after S3)"
UK_FIRM_PAY_SPREAD_EA_COST = "in-sample (rule F's scalar closed on HMRC's 2024-25 cost)"
UK_FIRM_PAY_SPREAD_METHOD = (
    "micro rows (not status 5-6; 1-9 employees) have paybill x (1 + lambda "
    "(q(u) - 1)) x c_g, q the held ASHE 2025 Table 4.7a section percentile "
    "curve (0 pounds at p0, flat above the top published percentile) over its "
    "own mean, u a keyed uniform on firm_id, c_g holding each pay-level "
    "group's micro paybill; one-employee companies keep the single-director "
    "flag with an assumed probability, by a keyed uniform on firm_id"
)

_PUBLIC_STATUSES = (5, 6)
_COMPANY = 1


# --- the curve ---------------------------------------------------------------


@dataclass(frozen=True)
class UKFirmPaySpreadCurve:
    """One curve key's piecewise-linear quantile function.

    ``u`` and ``pay`` are the knots, starting at (0, 0) and ending at u = 1
    (the top published percentile's pay carried flat); ``mu`` is the exact
    integral; ``q_max`` is the top pay over ``mu`` (``q_min`` is 0).
    """

    key: str
    u: tuple[float, ...]
    pay: tuple[float, ...]
    percentiles: tuple[int, ...]
    mu: float
    q_max: float


def uk_firm_pay_spread_curves(
    source: UKFirmPayDistributionSource,
) -> dict[str, UKFirmPaySpreadCurve]:
    """Each curve key with a published percentile: its curve. Pure.

    Raises ``ValueError`` (S4) if ``ALL`` is missing, a curve falls, or a mean
    is not finite and positive.
    """

    curves: dict[str, UKFirmPaySpreadCurve] = {}
    for key, published in source.section_percentiles.items():
        if not published:
            continue
        percentiles = tuple(sorted(int(p) for p in published))
        pays = [float(published[p]) for p in percentiles]
        u = [0.0, *(p / 100.0 for p in percentiles)]
        pay = [0.0, *pays]
        if u[-1] < 1.0:
            u.append(1.0)
            pay.append(pay[-1])
        if np.any(np.diff(pay) < 0) or np.any(np.diff(u) <= 0):
            raise ValueError(f"S4: UK firm pay spread curve {key} falls.")
        mu = math.fsum(
            (pay[i] + pay[i + 1]) / 2.0 * (u[i + 1] - u[i]) for i in range(len(u) - 1)
        )
        if not math.isfinite(mu) or mu <= 0:
            raise ValueError(
                f"S4: UK firm pay spread curve {key} mean is not positive."
            )
        curves[key] = UKFirmPaySpreadCurve(
            key=key,
            u=tuple(u),
            pay=tuple(pay),
            percentiles=percentiles,
            mu=mu,
            q_max=pay[-1] / mu,
        )
    if UK_FIRM_PAY_DISTRIBUTION_ALL_EMPLOYEES not in curves:
        raise ValueError("S4: UK firm pay spread needs the ALL curve.")
    return curves


def uk_firm_pay_spread_published_means(path: str | Path) -> dict[str, float | None]:
    """The fixture's published ``mean`` per key (a memo only; never used)."""

    path = Path(path)
    if path.is_dir():
        path = path / UK_FIRM_PAY_DISTRIBUTION_FILE
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    out: dict[str, float | None] = {}
    for key, cell in zip(frame["sic_section"], frame["mean"], strict=True):
        try:
            value = float(cell)
        except ValueError:
            value = None
        out[str(key).strip()] = value if value is None or math.isfinite(value) else None
    return out


def uk_firm_pay_spread_curve_keys(
    sections: np.ndarray, curves: dict[str, UKFirmPaySpreadCurve]
) -> np.ndarray:
    """Each row's curve key: its section if the curve is published, else ALL."""

    return np.array(
        [
            s if s in curves else UK_FIRM_PAY_DISTRIBUTION_ALL_EMPLOYEES
            for s in np.asarray(sections, dtype=object)
        ],
        dtype=object,
    )


def uk_firm_pay_spread_q(curve: UKFirmPaySpreadCurve, u: np.ndarray) -> np.ndarray:
    """q_c(u) = Q_c(u) / mu_c."""

    return np.interp(np.asarray(u, dtype=np.float64), curve.u, curve.pay) / curve.mu


# --- the sets ----------------------------------------------------------------


def _employees_and_sections(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Employees and SIC sections, as ``firm_pay_by_size`` reads them."""

    if {"firm_employees", "firm_sic_section"} <= set(frame.columns):
        employees = frame["firm_employees"].to_numpy()
        sections = frame["firm_sic_section"].astype(str).to_numpy(object)
        if not np.isin(sections, UK_FIRM_SIC_SECTIONS).all():
            raise ValueError(
                "UK firm firm_sic_section must be SICSection member names."
            )
    elif {"employment", "sic_code"} <= set(frame.columns):
        employees = frame["employment"].to_numpy()
        sections = uk_firm_sic_sections(frame["sic_code"])
    else:
        raise ValueError(
            "UK firm pay spread needs firm_employees and firm_sic_section, or "
            "employment and sic_code."
        )
    as_float = employees.astype(np.float64)
    if (
        not np.all(np.isfinite(as_float))
        or np.any(as_float != np.round(as_float))
        or np.any(as_float < 0)
    ):
        raise ValueError("UK firm employees must be non-negative whole numbers.")
    return as_float.astype(np.int64), np.asarray(sections, dtype=object)


def uk_firm_pay_spread_micro_mask(
    legal_status: np.ndarray, employees: np.ndarray
) -> np.ndarray:
    """Set M: not status 5-6, and 1 to 9 employees."""

    status = np.asarray(legal_status, dtype=np.int64)
    n = np.asarray(employees, dtype=np.int64)
    return (
        ~np.isin(status, _PUBLIC_STATUSES)
        & (n >= 1)
        & (n <= UK_FIRM_T5B_MICRO_MAX_EMPLOYEES)
    )


def _require(frame: pd.DataFrame, columns: tuple[str, ...], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"UK firm {what} needs {missing}.")


def _lam(lam: float) -> float:
    if isinstance(lam, bool) or not isinstance(lam, (int, float, np.floating)):
        raise ValueError("S4: UK firm pay spread lambda must be a number.")
    value = float(lam)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("S4: UK firm pay spread lambda must be finite and in [0, 1].")
    return value


def _share(share: float) -> float:
    if isinstance(share, bool) or not isinstance(share, (int, float, np.floating)):
        raise ValueError("UK firm single-director share must be a number.")
    value = float(share)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("UK firm single-director share must be finite and in [0, 1].")
    return value


# --- Part A: the spread ------------------------------------------------------


def uk_firm_pay_spread_factors(
    firms: pd.DataFrame,
    pay_rows: pd.DataFrame,
    paybill_source: UKFirmPaybillSource,
    curves: dict[str, UKFirmPaySpreadCurve],
    *,
    lam: float,
    seed: int,
    published_means: dict[str, float | None] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """``(new paybill per row, record)``; pure.

    ``firms`` must have ``firm_id`` (integers, each once), ``firm_weight``,
    ``ons_legal_status`` and ``firm_paybill``; ``pay_rows`` (the same rows,
    in order) gives employees and sections. Raises ``ValueError`` (S4) on a
    lambda outside [0, 1], a group whose denominator is not finite and
    positive, or a new paybill that is negative or not finite.
    """

    lam = _lam(lam)
    _require(
        firms,
        ("firm_id", "firm_weight", "ons_legal_status", "firm_paybill"),
        "pay spread",
    )
    if len(pay_rows) != len(firms):
        raise ValueError("UK firm pay spread pay_rows must match firms row for row.")
    employees, sections = _employees_and_sections(pay_rows)
    status = firms["ons_legal_status"].to_numpy(dtype=np.int64)
    weight = firms["firm_weight"].to_numpy(dtype=np.float64)
    paybill = firms["firm_paybill"].to_numpy(dtype=np.float64)
    ids = integer_record_keys(firms["firm_id"].to_numpy(), label="UK firm firm_id")
    micro = uk_firm_pay_spread_micro_mask(status, employees)
    groups = uk_firm_pay_by_size_groups(pay_rows, paybill_source)
    keys = uk_firm_pay_spread_curve_keys(sections, curves)
    means = published_means or {}

    record: dict[str, Any] = {
        "status": UK_FIRM_PAY_SPREAD_STATUS,
        "role": UK_FIRM_PAY_SPREAD_ROLE,
        "base": UK_FIRM_PAY_SPREAD_BASE,
        "ea_cost": UK_FIRM_PAY_SPREAD_EA_COST,
        "method": UK_FIRM_PAY_SPREAD_METHOD,
        "lambda": lam,
        "micro_max_employees": UK_FIRM_T5B_MICRO_MAX_EMPLOYEES,
        "spread_salt": UK_FIRM_T5B_SPREAD_SALT,
        "seed": int(seed),
        "curves": {
            key: {
                "percentiles": list(curve.percentiles),
                "mu": curve.mu,
                "published_mean": means.get(key),
                "q_min": 0.0,
                "q_max": curve.q_max,
            }
            for key, curve in sorted(curves.items())
            if key in set(keys[micro])
        },
        "m_rows": int(micro.sum()),
        "u_rows": int(np.isin(status, _PUBLIC_STATUSES).sum()),
        "untouched": "status 5-6 rows and rows without 1-9 employees",
        "weights": "unchanged",
        "headcounts": "unchanged",
        "targets": "none added",
    }
    if lam == 0.0:
        record.update(
            spread="none",
            groups={},
            changed_rows=0,
            m_min=1.0,
            m_max=1.0,
            factor_min=1.0,
            factor_max=1.0,
        )
        return paybill, record

    u = stable_identity_uniforms(
        ids[micro], seed=int(seed), salt=UK_FIRM_T5B_SPREAD_SALT
    )
    q = np.empty(int(micro.sum()), dtype=np.float64)
    micro_keys = keys[micro]
    for key in np.unique(micro_keys):
        at = micro_keys == key
        q[at] = uk_firm_pay_spread_q(curves[key], u[at])
    m_micro = 1.0 + lam * (q - 1.0)
    m = np.ones(len(firms), dtype=np.float64)
    m[micro] = m_micro

    new = paybill.copy()
    c = np.ones(len(firms), dtype=np.float64)
    group_record: dict[str, Any] = {}
    for group in sorted(set(groups[micro])):
        at = micro & (groups == group)
        before = math.fsum(weight[at] * paybill[at])
        denominator = math.fsum(weight[at] * paybill[at] * m[at])
        if not math.isfinite(denominator) or denominator <= 0:
            raise ValueError(
                f"S4: UK firm pay spread group {group} has a denominator that is "
                "not finite and positive."
            )
        c_g = before / denominator
        c[at] = c_g
        new[at] = paybill[at] * m[at] * c_g
        after = math.fsum(weight[at] * new[at])
        group_record[group] = {
            "c": c_g,
            "m_rows": int(at.sum()),
            "m_weight": math.fsum(weight[at]),
            "m_employees": math.fsum(weight[at] * employees[at]),
            "paybill_before": before,
            "paybill_after": after,
            "residual": (after / before - 1.0) if before else 0.0,
        }
    if not np.all(np.isfinite(new)) or np.any(new < 0):
        raise ValueError(
            "S4: UK firm pay spread gives a negative or non-finite paybill."
        )
    factor = m * c
    micro_ids = ids[micro]
    fac = factor[micro]
    # Ties are certain at a curve's flat top: each extreme's id is the smallest
    # firm_id among exact ties, so the record does not depend on row order.
    i_mmin = int(np.lexsort((micro_ids, m_micro))[0])
    i_mmax = int(np.lexsort((micro_ids, -m_micro))[0])
    i_fmin = int(np.lexsort((micro_ids, fac))[0])
    i_fmax = int(np.lexsort((micro_ids, -fac))[0])
    record.update(
        spread="applied",
        groups=group_record,
        changed_rows=int((new[micro] != paybill[micro]).sum()),
        m_min=float(m_micro.min()),
        m_min_firm_id=int(micro_ids[i_mmin]),
        m_max=float(m_micro.max()),
        m_max_firm_id=int(micro_ids[i_mmax]),
        factor_min=float(fac.min()),
        factor_min_firm_id=int(micro_ids[i_fmin]),
        factor_max=float(fac.max()),
        factor_max_firm_id=int(micro_ids[i_fmax]),
    )
    return new, record


def apply_uk_firm_pay_spread(
    firms: pd.DataFrame,
    pay_rows: pd.DataFrame,
    paybill_source: UKFirmPaybillSource,
    curves: dict[str, UKFirmPaySpreadCurve],
    *,
    lam: float,
    seed: int,
    published_means: dict[str, float | None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``(firms with the spread paybill, record)``; nothing else changes."""

    new, record = uk_firm_pay_spread_factors(
        firms,
        pay_rows,
        paybill_source,
        curves,
        lam=lam,
        seed=seed,
        published_means=published_means,
    )
    if record["spread"] == "none":
        return firms, record
    return firms.assign(firm_paybill=new), record


# --- Part B: the single-director draw ----------------------------------------


def uk_firm_single_director_switched_off_sha256(ids: np.ndarray) -> str:
    """sha256 of the sorted ids, comma-joined ASCII (the export check's tie)."""

    ordered = np.sort(np.asarray(ids, dtype=np.int64))
    return hashlib.sha256(
        ",".join(str(int(i)) for i in ordered).encode("ascii")
    ).hexdigest()


def uk_firm_single_director_draw(
    firms: pd.DataFrame, *, share: float, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """``(new single-director flag, record)``; pure.

    ``firms`` must have ``firm_id``, ``firm_weight`` and
    ``firm_is_single_director_company`` (the rule's flag). Candidates are the
    rows it flags; each keeps the flag when its keyed uniform is below
    ``share``. Share 1 returns the flag array unchanged.
    """

    share = _share(share)
    _require(
        firms,
        ("firm_id", "firm_weight", "firm_is_single_director_company"),
        "single-director draw",
    )
    flag = firms["firm_is_single_director_company"].to_numpy(dtype=bool)
    weight = firms["firm_weight"].to_numpy(dtype=np.float64)
    ids = integer_record_keys(firms["firm_id"].to_numpy(), label="UK firm firm_id")
    record: dict[str, Any] = {
        "share": share,
        "share_status": UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE_STATUS,
        "salt": UK_FIRM_T5B_SINGLE_DIRECTOR_SALT,
        "seed": int(seed),
        "candidate_rows": int(flag.sum()),
        "candidate_weight": math.fsum(weight[flag]),
    }
    if share == 1.0:
        record.update(
            draw="none",
            drawn_rows=int(flag.sum()),
            drawn_weight=math.fsum(weight[flag]),
            switched_off_rows=0,
            switched_off_weight=0.0,
            switched_off_ids_sha256=uk_firm_single_director_switched_off_sha256(
                np.array([], dtype=np.int64)
            ),
        )
        return flag, record
    v = stable_identity_uniforms(
        ids[flag], seed=int(seed), salt=UK_FIRM_T5B_SINGLE_DIRECTOR_SALT
    )
    new = np.zeros(len(firms), dtype=bool)
    new[flag] = v < share
    off = flag & ~new
    record.update(
        draw="applied",
        drawn_rows=int(new.sum()),
        drawn_weight=math.fsum(weight[new]),
        switched_off_rows=int(off.sum()),
        switched_off_weight=math.fsum(weight[off]),
        switched_off_ids_sha256=uk_firm_single_director_switched_off_sha256(ids[off]),
    )
    return new, record


def draw_uk_firm_single_director(
    firms: pd.DataFrame, *, share: float, seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``(firms with the drawn flag, record)``; nothing else changes."""

    flag, record = uk_firm_single_director_draw(firms, share=share, seed=seed)
    if record["draw"] == "none":
        return firms, record
    return firms.assign(firm_is_single_director_company=flag), record


def single_director_draw_for_export(
    pay_spread_record: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The export check's ``single_director_draw``: the draw record when it
    applied, else ``None`` (exact equality with the rule)."""

    if pay_spread_record is None:
        return None
    draw = pay_spread_record.get("single_director")
    if draw is None or draw.get("draw") != "applied":
        return None
    return draw

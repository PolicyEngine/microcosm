"""UK firm headcount, private 250+ firms: tier 2 step T6 (opt-in, post hoc).

Opt-in (``build_uk_firm_dataset(headcount_250_plus=True)``, CLI
``--headcount-250-plus``), status ``assumed``, role **input** (a post-solve
headcount assignment). It is the second attempt at headcount coverage (gap 2):
route (c) in its employee-total form, chosen after step 5's 250-499 band
failed (tier 2 decisions OS41-OS45), so the step is labelled post hoc. Its
base includes another post hoc step (T5-ph, after T5's stop S3).

**The rule.** S is the in-frame rows of ONS legal statuses 1-4 (BPE's private
sector, public corporations included) with employment of 250 or more where
the build calls this module (after the public-sector rescales, before the
paybill).

(a) The two top BPE 2025 Table 1 private rows come from step 5's public
    ``remap_uk_firm_large_headcount``, called unchanged: S is ranked by
    employment, highest first; the weighted top 1,970 take a truncated Pareto
    with BPE's 1000+ employment mean and the next 2,075 a truncated geometric
    with BPE's 500-999 mean.
(b) R is the S rows the remap left at 499 or less. Their remap values are
    discarded.
(c) R is ordered by pre-step employment, ties by a keyed uniform on
    ``firm_id`` (salt ``uk_firm_t6_250_499_rank``), lowest first.
(d) The row at weighted mid-rank quantile q takes the smallest k in 250..499
    employees with F(k) >= q, F the CDF of the truncated geometric
    p(k) ~ r ** (k - 250), r fitted to a mean mu. mu* is the smallest mu in
    [250, 499] with the weighted employee total of R at least BPE's 250-499
    employees (1,487,000), found by bisection. The total's excess over BPE
    (the residual) must be at most 1,487 (0.1%).
(e) Each R row's employment is its employees plus the assumed working
    proprietors of its legal status.

No weight, status, section, turnover or public headcount changes, and no row
outside S changes here. Every consumer of headcount runs after the call and
reads the new employment (paybill, T5's pay level by size, the
below-threshold pair, R&D, rateable value, Employment Allowance take-up).

**Named residuals.** The 250-499 count excess (R's weight against BPE's
4,290); top-block edge rows (status 2-3 rows the remap puts at 500 or 1000
employment whose employees fall in the band below); the employee residual;
in-frame status 3 rows with employment 250-251 whose employees move from
200-249 to 250-499.

**Record fields** (``uk_firm_headcount_250_plus``), each read by key:

- ``p_rows``, ``p_weight``: rows and weighted firms in S.
- ``top_1000_rows``, ``top_1000_weight``, ``top_1000_employees``: S rows the
  remap put at 1000 or more employment, their weighted count and weighted
  employees (employment less proprietors).
- ``top_500_rows``, ``top_500_weight``, ``top_500_employees``: the same for
  500-999 employment.
- ``top_block_edge_rows``, ``top_block_edge_weight``: top-block rows whose
  employees fall below their block's lower edge (500 or 1000).
- ``r_rows``, ``r_weight`` (W_R, the realised 250-499 count),
  ``r_count_residual`` (W_R - 4,290), ``r_employees`` (weighted employees of
  R after the step), ``r_employee_residual`` (r_employees - 1,487,000).
- ``mu_star``, ``ratio`` (the geometric ratio at mu*), ``clipped`` (the fit
  clipped mu*), ``bisection_iterations``, ``monotone_on_path`` (the
  employee total never fell as mu rose, over every mu the search evaluated).
- ``moved_rows``, ``moved_weight``: rows whose employment changed, and their
  weighted count. ``delta_employees``: the weighted change in employees over
  S.
- ``edge_200_249_rows``, ``edge_200_249_weight``: S rows whose employees were
  under 250 before the step and are 250 or more after.
- ``bpe``: the BPE Table 1 figures used, and ``bpe_sha256``.

BPE is not a Chronicle source, so the flag stays out of default builds. The
250+ employee bands are in-sample once it is on.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_ASSUMED_PROPRIETORS,
    UK_FIRM_BPE_SIZE_BANDS_FILE,
    UK_FIRM_MID_BAND_STATUSES,
    UKFirmBPESource,
    fit_truncated_geometric,
    remap_uk_firm_large_headcount,
    uk_firm_employees,
)

UK_FIRM_HEADCOUNT_250_PLUS_STATUS = "assumed"
UK_FIRM_HEADCOUNT_250_PLUS_ROLE = "input (post-solve headcount, private 250+)"
UK_FIRM_HEADCOUNT_250_PLUS_BASE = "includes a post hoc step (T5-ph, after T5's S3)"
UK_FIRM_HEADCOUNT_250_PLUS_ROUTE = "(c), employee-total form"
UK_FIRM_HEADCOUNT_250_PLUS_EA = "EA cost a check, not in-sample"
#: The salt (and key label) of the 250-499 tie-break.
UK_FIRM_T6_250_499_SALT = "uk_firm_t6_250_499_rank"
#: BPE 2025 Table 1 private figures the rule reads; checked against the source.
UK_FIRM_T6_250_499_EMPLOYEES = 1_487_000
UK_FIRM_T6_250_499_BUSINESSES = 4_290
UK_FIRM_T6_1000_BUSINESSES = 1_970
UK_FIRM_T6_500_BUSINESSES = 2_075
UK_FIRM_T6_1000_EMPLOYEES = 8_307_000
#: The largest allowed excess of R's weighted employees over BPE's (0.1%).
UK_FIRM_T6_EMPLOYEE_RESIDUAL_LIMIT = 1_487
UK_FIRM_T6_LOW = 250
UK_FIRM_T6_HIGH = 499
UK_FIRM_T6_MU_TOLERANCE = 1e-9
UK_FIRM_T6_MAX_ITERATIONS = 100
#: Feasibility of R's realised weight: 1,487,000 / 499 and 1,487,000 / 250.
UK_FIRM_T6_MIN_R_WEIGHT = UK_FIRM_T6_250_499_EMPLOYEES / UK_FIRM_T6_HIGH
UK_FIRM_T6_MAX_R_WEIGHT = UK_FIRM_T6_250_499_EMPLOYEES / UK_FIRM_T6_LOW
UK_FIRM_HEADCOUNT_250_PLUS_METHOD = (
    "Tier 2 step T6 (post hoc; route (c), employee-total form). For in-frame "
    "ONS legal statuses 1-4 at 250+ employment, the 1000+ and 500-999 rows of "
    "DBT Business Population Estimates 2025 Table 1 (private) are met in count "
    "and mean by step 5's large remap, unchanged. The remaining firms share "
    "BPE's 250-499 employee total (1,487k): ordered by employment (ties keyed "
    "on firm_id), each takes a weighted mid-rank quantile of a truncated "
    "geometric on 250-499 employees whose mean is the smallest giving that "
    "total. Weights, statuses and public headcount are unchanged; the 250-499 "
    "count excess is a named residual."
)


class UKFirmHeadcount250PlusStopError(ValueError):
    """A pre-registered T6 stop: ``code`` is its label (S3, S4 or S6)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"T6 stop {code}: {message}")
        self.code = code


def _in_frame(firms: pd.DataFrame) -> np.ndarray:
    """Rows in the ONS frame (every row when ``in_frame`` is absent)."""

    if "in_frame" not in firms.columns:
        return np.ones(len(firms), dtype=bool)
    return firms["in_frame"].to_numpy(bool)


def _proprietors(status: np.ndarray) -> np.ndarray:
    per_status = np.zeros(max(UK_FIRM_ASSUMED_PROPRIETORS) + 1, dtype=np.int64)
    for code, owners in UK_FIRM_ASSUMED_PROPRIETORS.items():
        per_status[code] = owners
    return per_status[status]


def geometric_pmf(low: int, high: int, ratio: float) -> np.ndarray:
    """p(k) ~ ratio ** (k - low) on low..high, normalised (float64).

    The same arithmetic as step 5's private ``_geometric_pmf``; a test shows
    the two equal on a grid.
    """

    steps = np.arange(high - low + 1, dtype=np.float64)
    log = steps * np.log(ratio)
    weights = np.exp(log - log.max())
    return weights / weights.sum()


def uk_firm_t6_bpe_figures(source: UKFirmBPESource) -> dict[str, float]:
    """The BPE Table 1 private figures T6 reads; stop S6 unless they equal the
    pre-registered values."""

    table_1 = source.size_bands[
        (source.size_bands["table"] == "Table 1")
        & (source.size_bands["sector"] == "private_sector")
    ].set_index("size_band")
    figures = {
        "250_499_employees": float(table_1.loc["250 to 499", "employees_thousand"])
        * 1_000.0,
        "250_499_businesses": float(table_1.loc["250 to 499", "business_number"]),
        "1000_plus_businesses": float(table_1.loc["1000 or more", "business_number"]),
        "500_999_businesses": float(table_1.loc["500 to 999", "business_number"]),
        "1000_plus_employees": float(table_1.loc["1000 or more", "employees_thousand"])
        * 1_000.0,
    }
    expected = {
        "250_499_employees": UK_FIRM_T6_250_499_EMPLOYEES,
        "250_499_businesses": UK_FIRM_T6_250_499_BUSINESSES,
        "1000_plus_businesses": UK_FIRM_T6_1000_BUSINESSES,
        "500_999_businesses": UK_FIRM_T6_500_BUSINESSES,
        "1000_plus_employees": UK_FIRM_T6_1000_EMPLOYEES,
    }
    for name, value in expected.items():
        if figures[name] != float(value):
            raise UKFirmHeadcount250PlusStopError(
                "S6", f"BPE {name} is {figures[name]}, not {value}."
            )
    return figures


def _employees_at(mu: float, quantile: np.ndarray) -> tuple[np.ndarray, float, bool]:
    ratio, _, clipped = fit_truncated_geometric(UK_FIRM_T6_LOW, UK_FIRM_T6_HIGH, mu)
    cdf = np.cumsum(geometric_pmf(UK_FIRM_T6_LOW, UK_FIRM_T6_HIGH, ratio))
    index = np.minimum(
        np.searchsorted(cdf, quantile, side="left"), UK_FIRM_T6_HIGH - UK_FIRM_T6_LOW
    )
    return UK_FIRM_T6_LOW + index.astype(np.int64), ratio, clipped


def uk_firm_headcount_250_plus_assignment(
    firms: pd.DataFrame,
    source: UKFirmBPESource,
    *,
    seed: int,
    weight_column: str = "firm_weight",
    employment_column: str = "employment",
    id_column: str = "firm_id",
) -> tuple[np.ndarray, dict[str, Any]]:
    """New employment per row (int64, row order) and the record (module
    docstring). Pure: ``firms`` is not changed. Raises
    ``UKFirmHeadcount250PlusStopError`` on stops S3 (feasibility), S4 (the rule)
    and S6 (the source)."""

    bpe = uk_firm_t6_bpe_figures(source)
    employment = firms[employment_column].to_numpy(np.float64)
    if (
        not np.all(np.isfinite(employment))
        or np.any(employment != np.round(employment))
        or np.any(employment < 0)
    ):
        raise ValueError("UK firm employment must be non-negative whole numbers.")
    employment = employment.astype(np.int64)
    status = firms["ons_legal_status"].to_numpy().astype(np.int64)
    weight = np.maximum(firms[weight_column].to_numpy(np.float64), 0.0)
    ids = firms[id_column].to_numpy()
    s_mask = (
        np.isin(status, UK_FIRM_MID_BAND_STATUSES)
        & (employment >= UK_FIRM_T6_LOW)
        & _in_frame(firms)
    )

    remapped = remap_uk_firm_large_headcount(
        firms,
        source,
        seed=seed,
        weight_column=weight_column,
        employment_column=employment_column,
    )
    after_a = remapped[employment_column].to_numpy(np.float64).astype(np.int64)
    outside = ~s_mask
    if not np.array_equal(after_a[outside], employment[outside]):
        raise UKFirmHeadcount250PlusStopError(
            "S4", "the large remap changed a row outside S."
        )
    top_1000 = s_mask & (after_a >= 1000)
    top_500 = s_mask & (after_a >= 500) & (after_a < 1000)
    r_mask = s_mask & (after_a <= UK_FIRM_T6_HIGH)
    if np.any(s_mask & (after_a < UK_FIRM_T6_LOW)):
        raise UKFirmHeadcount250PlusStopError(
            "S4", "the large remap put an S row below 250."
        )

    r_rows = np.flatnonzero(r_mask)
    r_weight = float(weight[r_rows].sum())
    if not (UK_FIRM_T6_MIN_R_WEIGHT <= r_weight <= UK_FIRM_T6_MAX_R_WEIGHT):
        raise UKFirmHeadcount250PlusStopError(
            "S3",
            f"the realised 250-499 weight {r_weight:.3f} is outside "
            f"[{UK_FIRM_T6_MIN_R_WEIGHT:.3f}, {UK_FIRM_T6_MAX_R_WEIGHT:.3f}].",
        )
    keys = integer_record_keys(ids[r_rows], label=UK_FIRM_T6_250_499_SALT)
    ties = stable_identity_uniforms(keys, seed=int(seed), salt=UK_FIRM_T6_250_499_SALT)
    ordered = r_rows[np.lexsort((ties, employment[r_rows]))]
    mass = weight[ordered]
    upper = np.cumsum(mass)
    quantile = (upper - 0.5 * mass) / r_weight
    target = float(bpe["250_499_employees"])

    path: list[tuple[float, float]] = []

    def total(mu: float) -> tuple[float, np.ndarray, float, bool]:
        values, ratio, clipped = _employees_at(mu, quantile)
        value = float(np.dot(mass, values))
        path.append((mu, value))
        return value, values, ratio, clipped

    low, high = float(UK_FIRM_T6_LOW), float(UK_FIRM_T6_HIGH)
    high_total, values, ratio, clipped = total(high)
    if high_total < target:
        raise UKFirmHeadcount250PlusStopError(
            "S4", "R cannot reach BPE's 250-499 employees inside 250-499."
        )
    iterations = 0
    while high - low > UK_FIRM_T6_MU_TOLERANCE:
        if iterations >= UK_FIRM_T6_MAX_ITERATIONS:
            raise UKFirmHeadcount250PlusStopError(
                "S4", "the bisection did not converge."
            )
        middle = 0.5 * (low + high)
        if total(middle)[0] >= target:
            high = middle
        else:
            low = middle
        iterations += 1
    mu_star = high
    star_total, values, ratio, clipped = total(mu_star)
    by_mu = sorted(path)
    monotone = all(
        later[1] >= earlier[1] for earlier, later in zip(by_mu, by_mu[1:], strict=False)
    )
    residual = star_total - target
    if not monotone:
        raise UKFirmHeadcount250PlusStopError(
            "S4", "the employee total fell as mu rose."
        )
    if clipped:
        raise UKFirmHeadcount250PlusStopError(
            "S4", f"the geometric fit clipped mu*={mu_star}."
        )
    if not (0.0 <= residual <= UK_FIRM_T6_EMPLOYEE_RESIDUAL_LIMIT):
        raise UKFirmHeadcount250PlusStopError(
            "S4", f"the employee residual {residual:.3f} is outside [0, 1487]."
        )
    if np.any((values < UK_FIRM_T6_LOW) | (values > UK_FIRM_T6_HIGH)):
        raise UKFirmHeadcount250PlusStopError(
            "S4", "an R row is outside 250-499 employees."
        )

    result = after_a.copy()
    result[ordered] = values + _proprietors(status[ordered])

    employees_before = uk_firm_employees(status, employment)
    employees_after = uk_firm_employees(status, result)
    top_1000_employees = employees_after[top_1000]
    top_500_employees = employees_after[top_500]
    edge = (top_1000 & (employees_after < 1000)) | (top_500 & (employees_after < 500))
    edge_200 = (
        s_mask
        & (employees_before < UK_FIRM_T6_LOW)
        & (employees_after >= UK_FIRM_T6_LOW)
    )
    moved = result != employment
    record: dict[str, Any] = {
        "status": UK_FIRM_HEADCOUNT_250_PLUS_STATUS,
        "role": UK_FIRM_HEADCOUNT_250_PLUS_ROLE,
        "base": UK_FIRM_HEADCOUNT_250_PLUS_BASE,
        "route": UK_FIRM_HEADCOUNT_250_PLUS_ROUTE,
        "ea_cost": UK_FIRM_HEADCOUNT_250_PLUS_EA,
        "method": UK_FIRM_HEADCOUNT_250_PLUS_METHOD,
        "seed": int(seed),
        "salt": UK_FIRM_T6_250_499_SALT,
        "bpe_sha256": dict(source.sha256),
        "bpe": bpe,
        "p_rows": int(s_mask.sum()),
        "p_weight": float(weight[s_mask].sum()),
        "top_1000_rows": int(top_1000.sum()),
        "top_1000_weight": float(weight[top_1000].sum()),
        "top_1000_employees": float(np.dot(weight[top_1000], top_1000_employees)),
        "top_500_rows": int(top_500.sum()),
        "top_500_weight": float(weight[top_500].sum()),
        "top_500_employees": float(np.dot(weight[top_500], top_500_employees)),
        "top_block_edge_rows": int(edge.sum()),
        "top_block_edge_weight": float(weight[edge].sum()),
        "r_rows": int(r_rows.size),
        "r_weight": r_weight,
        "r_count_residual": r_weight - float(bpe["250_499_businesses"]),
        "r_employees": star_total,
        "r_employee_residual": residual,
        "mu_star": float(mu_star),
        "ratio": float(ratio),
        "clipped": bool(clipped),
        "bisection_iterations": int(iterations),
        "monotone_on_path": bool(monotone),
        "moved_rows": int(moved.sum()),
        "moved_weight": float(weight[moved].sum()),
        "delta_employees": float(
            np.dot(weight[s_mask], (employees_after - employees_before)[s_mask])
        ),
        "edge_200_249_rows": int(edge_200.sum()),
        "edge_200_249_weight": float(weight[edge_200].sum()),
        "outside_s_rows": "untouched",
        "weights": "unchanged",
        "source_file": UK_FIRM_BPE_SIZE_BANDS_FILE,
    }
    return result, record


def apply_uk_firm_headcount_250_plus(
    firms: pd.DataFrame,
    source: UKFirmBPESource,
    *,
    seed: int,
    employment_column: str = "employment",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A copy of ``firms`` with T6's employment, and the record."""

    result, record = uk_firm_headcount_250_plus_assignment(
        firms, source, seed=seed, employment_column=employment_column
    )
    out = firms.copy()
    out[employment_column] = result.astype(out[employment_column].dtype)
    return out, record

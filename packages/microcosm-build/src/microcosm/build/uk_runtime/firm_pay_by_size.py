"""UK firm pay level by employer size band (tier 2 step T5; opt-in).

ASHE 2003-2015 "Estimates of weekly gross earnings by employer size band,
UK" (ONS user-requested data 004960, Table B, all employees, mean gross
weekly earnings) gives a pay relativity for each of seven enterprise size
bands: rho_b is the mean, over the window ``UK_FIRM_PAY_BY_SIZE_WINDOW``
("2011 soc10", 2012, 2013, 2014, "2015p"), of the band's mean divided by the
all-employees mean.

Right after ``assign_uk_firm_paybill`` (employees x the section's ASHE 2025
mean), each non-public row with employees (set K: ONS legal statuses 1-4
and 7, in or out of frame) gets

    firm_paybill <- firm_paybill x phi,  phi = k_g x rho_b(row),

where b is the ASHE band of the row's BPE employee size band
(``UK_FIRM_PAY_BY_SIZE_BAND_MAP``) and g the row's pay-level group: its SIC
section if the paybill source publishes that section, else
``"all_employees"`` (the group ``uk_firm_paybill_mean_pay`` uses). k_g holds
the group's non-public weighted paybill:

    k_g = fsum_{K_g}(w n) / fsum_{K_g}(w n rho_b).

Statuses 5 and 6 (set U, in or out of frame) are untouched, and so are rows
with no employees. A phi within 1e-12 of 1 is set to exactly 1, so a group
whose K rows all sit in one ASHE band keeps its paybill bit for bit. No
row, weight, status or headcount changes, and no random number is read.

Record ``uk_firm_pay_by_size`` count fields (read them by key; none is
another's difference):

- ``groups[g].k_rows``: K rows in group g (U rows and rows without employees
  are not counted);
- ``groups[g].k_weight`` / ``k_employees``: their summed weight and weighted
  employees;
- ``groups[g].paybill_before`` / ``paybill_after``: their weighted paybill
  before and after the factor; ``residual`` is (after - before) / before;
- ``bands[b].k_rows`` / ``k_weighted_employees``: K rows in ASHE band b and
  their weighted employees; ``phi_min`` / ``phi_max`` over those rows;
- ``u_rows``: rows with status 5 or 6 (all of them, any employees);
- ``k_rows``: all K rows; ``changed_rows``: K rows whose phi is not 1.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_headcount import uk_firm_employee_size_bands
from microcosm.build.uk_runtime.firm_paybill import UKFirmPaybillSource
from microcosm.build.uk_runtime.firm_table import (
    UK_FIRM_SIC_SECTIONS,
    uk_firm_sic_sections,
)

UK_FIRM_PAY_BY_SIZE_FILE = "ashe_weekly_pay_by_employer_size.csv"
UK_FIRM_PAY_BY_SIZE_SOURCE_COLUMNS = ("statistic", "band", "period", "value", "marker")
UK_FIRM_PAY_BY_SIZE_ASHE_BANDS: tuple[str, ...] = (
    "below_20",
    "20_49",
    "50_99",
    "100_249",
    "250_499",
    "500_999",
    "1000_plus",
)
UK_FIRM_PAY_BY_SIZE_ROWS: tuple[str, ...] = ("all", *UK_FIRM_PAY_BY_SIZE_ASHE_BANDS)
#: BPE employee size band (``firm_employee_size_band``) to ASHE band; band 0
#: has no employees and takes factor 1.
UK_FIRM_PAY_BY_SIZE_BAND_MAP: Mapping[str, str] = MappingProxyType(
    {
        "1": "below_20",
        "2-4": "below_20",
        "5-9": "below_20",
        "10-19": "below_20",
        "20-49": "20_49",
        "50-99": "50_99",
        "100-199": "100_249",
        "200-249": "100_249",
        "250-499": "250_499",
        "500-999": "500_999",
        "1000+": "1000_plus",
    }
)
UK_FIRM_PAY_BY_SIZE_PERIODS: tuple[str, ...] = (
    "2003",
    "2004",
    "2004 exc.",
    "2005",
    "2006",
    "2006*",
    "2007",
    "2008",
    "2009",
    "2010",
    "2011 soc00",
    "2011 soc10",
    "2012",
    "2013",
    "2014",
    "2015p",
)
UK_FIRM_PAY_BY_SIZE_WINDOW: tuple[str, ...] = (
    "2011 soc10",
    "2012",
    "2013",
    "2014",
    "2015p",
)
UK_FIRM_PAY_BY_SIZE_MEAN = "mean_weekly_gbp"
UK_FIRM_PAY_BY_SIZE_MEDIAN = "median_weekly_gbp"
UK_FIRM_PAY_BY_SIZE_SHARE = "jobs_share_percent"
UK_FIRM_PAY_BY_SIZE_SHARE_PERIOD = "2015"
UK_FIRM_PAY_BY_SIZE_STATUS = "assumed"
UK_FIRM_PAY_BY_SIZE_METHOD = (
    "ASHE 2011-2015 (Table B, all employees, mean gross weekly earnings) "
    "enterprise size band relativity, window mean of band mean / all mean, "
    "applied within each pay-level group (SIC section) to non-public rows "
    "(statuses 1-4, 7) with employees, renormalised so the group's "
    "non-public weighted paybill is unchanged; statuses 5-6 untouched"
)
UK_FIRM_PAY_BY_SIZE_PUBLIC_STATUSES = (5, 6)
UK_FIRM_PAY_BY_SIZE_ALL_EMPLOYEES_GROUP = "all_employees"
_PHI_SNAP = 1e-12

# Consistency limits (pre-registration section 3).
UK_FIRM_PAY_BY_SIZE_E1_LIMIT = 0.05
UK_FIRM_PAY_BY_SIZE_E2_RANGE = (90.0, 101.0)
UK_FIRM_PAY_BY_SIZE_E2_ALL_RANGE = (99.0, 101.0)
UK_FIRM_PAY_BY_SIZE_E3_RANGE = (0.3, 3.0)
UK_FIRM_PAY_BY_SIZE_E4_LIMIT = 0.04
UK_FIRM_PAY_BY_SIZE_E5_LIMIT = 0.08


@dataclass(frozen=True)
class UKFirmPayBySizeSource:
    """The ASHE size table: relativities, window ratios, shares and checks.

    ``rho`` maps each ASHE band to its window-mean relativity; ``ratios``
    maps band -> period -> band mean / all mean (periods with both means);
    ``means`` maps row ("all" or a band) -> period -> the published mean
    (missing periods absent); ``shares`` maps each ASHE band to its 2015
    jobs share (percent); ``checks`` holds E1-E4.
    """

    rho: Mapping[str, float]
    ratios: Mapping[str, Mapping[str, float]]
    means: Mapping[str, Mapping[str, float]]
    medians: Mapping[str, float]
    shares: Mapping[str, float]
    all_share: float | None
    checks: Mapping[str, Any]
    file: str
    sha256: str
    #: T5-ph only (post hoc, after S3): the label, and the bands whose window
    #: range exceeds E4's limit ("window-unstable"); ``None`` and ``()`` on the
    #: pre-registered path, where E4 stops.
    post_hoc: str | None = None
    window_unstable: tuple[str, ...] = ()


def _number(text: str, where: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(
            f"S2: UK firm pay by size {where}: {text!r} is not a number."
        ) from None
    if not math.isfinite(value):
        raise ValueError(f"S2: UK firm pay by size {where} must be finite.")
    return value


def uk_firm_pay_by_size_checks(
    means: Mapping[str, Mapping[str, float]],
    shares: Mapping[str, float],
    all_share: float | None,
) -> dict[str, Any]:
    """E1-E4 from the means and shares (pre-registration section 3)."""

    bands = UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
    last = UK_FIRM_PAY_BY_SIZE_WINDOW[-1]
    s = [shares[b] for b in bands]
    weighted = math.fsum(si * means[b][last] for si, b in zip(s, bands, strict=True))
    implied = weighted / math.fsum(s)
    m_all = means["all"][last]
    e1_gap = abs(implied - m_all)
    total = math.fsum(s)
    ratios = {
        b: [means[b][y] / means["all"][y] for y in UK_FIRM_PAY_BY_SIZE_WINDOW]
        for b in bands
    }
    rho = {b: math.fsum(r) / len(r) for b, r in ratios.items()}
    spread = {b: max(r) - min(r) for b, r in ratios.items()}
    low, high = UK_FIRM_PAY_BY_SIZE_E3_RANGE
    return {
        "E1": {
            "implied_all_mean": implied,
            "published_all_mean": m_all,
            "gap_over_all": e1_gap / m_all,
            "limit": UK_FIRM_PAY_BY_SIZE_E1_LIMIT,
            "holds": e1_gap <= UK_FIRM_PAY_BY_SIZE_E1_LIMIT * m_all,
        },
        "E2": {
            "band_share_total": total,
            "all_share": all_share,
            "holds": (
                UK_FIRM_PAY_BY_SIZE_E2_RANGE[0]
                <= total
                <= UK_FIRM_PAY_BY_SIZE_E2_RANGE[1]
                and (
                    all_share is None
                    or UK_FIRM_PAY_BY_SIZE_E2_ALL_RANGE[0]
                    <= all_share
                    <= UK_FIRM_PAY_BY_SIZE_E2_ALL_RANGE[1]
                )
            ),
        },
        "E3": {
            "rho": rho,
            "range": list(UK_FIRM_PAY_BY_SIZE_E3_RANGE),
            "holds": all(math.isfinite(v) and low < v < high for v in rho.values()),
        },
        "E4": {
            "window_range": spread,
            "worst": max(spread.values()),
            "limit": UK_FIRM_PAY_BY_SIZE_E4_LIMIT,
            "holds": all(v <= UK_FIRM_PAY_BY_SIZE_E4_LIMIT for v in spread.values()),
        },
    }


def uk_firm_pay_by_size_reports(source: UKFirmPayBySizeSource) -> dict[str, Any]:
    """E5-E7 (report only): the long path, the median memo, the 2015p memo."""

    last = UK_FIRM_PAY_BY_SIZE_WINDOW[-1]
    e5 = {}
    for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS:
        path = source.ratios[b]
        values = [path[y] for y in UK_FIRM_PAY_BY_SIZE_PERIODS if y in path]
        first = path.get(UK_FIRM_PAY_BY_SIZE_PERIODS[0])
        e5[b] = {
            "path": dict(path),
            "range": max(values) - min(values),
            "last_minus_first": None if first is None else path[last] - first,
            "vintage_sensitive": max(values) - min(values)
            > UK_FIRM_PAY_BY_SIZE_E5_LIMIT,
        }
    median_all = source.medians.get("all")
    e6 = {
        b: (
            None
            if median_all is None or b not in source.medians
            else source.medians[b] / median_all
        )
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
    }
    e7 = {
        b: {
            "rho_2015p": source.ratios[b][last],
            "abs_rho_minus_2015p": abs(source.rho[b] - source.ratios[b][last]),
        }
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
    }
    return {"E5": e5, "E6": e6, "E7": e7}


UK_FIRM_PAY_BY_SIZE_POST_HOC = "T5-ph (post hoc, after S3)"


def read_uk_firm_pay_by_size_source(
    path: str | Path, *, post_hoc_t5ph: bool = False
) -> UKFirmPayBySizeSource:
    """Read the fixture from a directory or the CSV itself; E1-E4 recomputed.

    With ``post_hoc_t5ph`` (T5-ph, post hoc, after S3) E4 is a report, not a
    stop: the source carries the label and the window-unstable bands.

    Raises ``ValueError`` (the message names S2 or, for E4, S3) unless the
    file has exactly the 144 rows (mean x 8 rows x 16 periods, median x 8 x
    2015p, jobs share x 8 x 2015), every window mean is a positive number,
    every band's jobs share is a number in [0, 100], no row has both a value
    and a marker, and E1-E4 hold.
    """

    path = Path(path)
    if path.is_dir():
        path = path / UK_FIRM_PAY_BY_SIZE_FILE
    payload = path.read_bytes()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != UK_FIRM_PAY_BY_SIZE_SOURCE_COLUMNS:
        raise ValueError(
            f"S2: UK firm pay by size columns {list(frame.columns)} are not "
            f"{list(UK_FIRM_PAY_BY_SIZE_SOURCE_COLUMNS)}."
        )
    expected = (
        [
            (UK_FIRM_PAY_BY_SIZE_MEAN, b, y)
            for b in UK_FIRM_PAY_BY_SIZE_ROWS
            for y in UK_FIRM_PAY_BY_SIZE_PERIODS
        ]
        + [
            (UK_FIRM_PAY_BY_SIZE_MEDIAN, b, UK_FIRM_PAY_BY_SIZE_WINDOW[-1])
            for b in UK_FIRM_PAY_BY_SIZE_ROWS
        ]
        + [
            (UK_FIRM_PAY_BY_SIZE_SHARE, b, UK_FIRM_PAY_BY_SIZE_SHARE_PERIOD)
            for b in UK_FIRM_PAY_BY_SIZE_ROWS
        ]
    )
    keys = list(zip(frame["statistic"], frame["band"], frame["period"], strict=True))
    if keys != expected:
        raise ValueError(
            f"S2: UK firm pay by size rows are not the {len(expected)} expected "
            "(statistic, band, period) rows in order."
        )
    means: dict[str, dict[str, float]] = {b: {} for b in UK_FIRM_PAY_BY_SIZE_ROWS}
    medians: dict[str, float] = {}
    shares: dict[str, float] = {}
    all_share: float | None = None
    for (stat, band, period), value, marker in zip(
        keys, frame["value"].str.strip(), frame["marker"].str.strip(), strict=True
    ):
        where = f"{stat} {band} {period}"
        if value and marker:
            raise ValueError(
                f"S2: UK firm pay by size {where} has a value and a marker."
            )
        if not value:
            if (
                stat == UK_FIRM_PAY_BY_SIZE_MEAN
                and period in UK_FIRM_PAY_BY_SIZE_WINDOW
            ):
                raise ValueError(
                    f"S2: UK firm pay by size {where} is missing (window)."
                )
            if stat == UK_FIRM_PAY_BY_SIZE_SHARE and band != "all":
                raise ValueError(f"S2: UK firm pay by size {where} is missing.")
            continue
        number = _number(value, where)
        if stat == UK_FIRM_PAY_BY_SIZE_SHARE:
            # A band's share must lie in [0, 100]; the All share is judged by
            # E2 alone ([99, 101]), as the extraction tool judges it.
            if band != "all" and not 0 <= number <= 100:
                raise ValueError(
                    f"S2: UK firm pay by size {where} is outside [0, 100]."
                )
            if band == "all":
                all_share = number
            else:
                shares[band] = number
            continue
        if number <= 0:
            raise ValueError(f"S2: UK firm pay by size {where} must be positive.")
        if stat == UK_FIRM_PAY_BY_SIZE_MEAN:
            means[band][period] = number
        else:
            medians[band] = number
    checks = uk_firm_pay_by_size_checks(means, shares, all_share)
    for name in ("E1", "E2", "E3"):
        if not checks[name]["holds"]:
            # Names only, never values (N10).
            raise ValueError(f"S2: UK firm pay by size check {name} fails.")
    unstable = tuple(
        b
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
        if checks["E4"]["window_range"][b] > UK_FIRM_PAY_BY_SIZE_E4_LIMIT
    )
    if not checks["E4"]["holds"] and not post_hoc_t5ph:
        raise ValueError(
            f"S3: UK firm pay by size check E4 fails for bands {list(unstable)}."
        )
    ratios = {
        b: MappingProxyType(
            {
                y: means[b][y] / means["all"][y]
                for y in UK_FIRM_PAY_BY_SIZE_PERIODS
                if y in means[b] and y in means["all"]
            }
        )
        for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS
    }
    return UKFirmPayBySizeSource(
        rho=MappingProxyType(dict(checks["E3"]["rho"])),
        ratios=MappingProxyType(ratios),
        means=MappingProxyType({b: MappingProxyType(v) for b, v in means.items()}),
        medians=MappingProxyType(medians),
        shares=MappingProxyType(shares),
        all_share=all_share,
        checks=MappingProxyType(checks),
        file=path.name,
        sha256=hashlib.sha256(payload).hexdigest(),
        post_hoc=UK_FIRM_PAY_BY_SIZE_POST_HOC if post_hoc_t5ph else None,
        window_unstable=unstable if post_hoc_t5ph else (),
    )


# --- the rule ----------------------------------------------------------------


def _employees_and_sections(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Employees and SIC sections, exactly as ``firm_paybill`` reads them.

    A copy of ``firm_paybill._employees_and_sections`` (kept private there);
    a test checks the groups it gives against ``uk_firm_paybill_mean_pay``.
    """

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
            "UK firm pay by size needs firm_employees and firm_sic_section, or "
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


def uk_firm_pay_by_size_groups(
    pay_rows: pd.DataFrame, paybill_source: UKFirmPaybillSource
) -> np.ndarray:
    """Each row's pay-level group: its section if published, else all employees."""

    _, sections = _employees_and_sections(pay_rows)
    published = set(paybill_source.section_mean)
    return np.array(
        [
            s if s in published else UK_FIRM_PAY_BY_SIZE_ALL_EMPLOYEES_GROUP
            for s in sections
        ],
        dtype=object,
    )


def uk_firm_pay_by_size_factors(
    firms: pd.DataFrame,
    pay_rows: pd.DataFrame,
    paybill_source: UKFirmPaybillSource,
    source: UKFirmPayBySizeSource,
) -> tuple[np.ndarray, dict[str, Any]]:
    """``(phi per row, record)``; pure. ``firms`` carries ``firm_paybill``.

    ``firms`` must have ``firm_weight``, ``ons_legal_status``,
    ``firm_paybill`` and ``source_firm_id``; ``pay_rows`` (the same rows, in
    order) gives employees and sections. Raises ``ValueError`` (S4) on a
    non-positive or non-finite rho, a K row with an unmapped band, or a group
    whose denominator is zero or not finite.
    """

    for column in ("firm_weight", "ons_legal_status", "firm_paybill", "source_firm_id"):
        if column not in firms.columns:
            raise ValueError(f"UK firm pay by size needs {column}.")
    if len(firms) != len(pay_rows):
        raise ValueError("UK firm pay by size: firms and pay_rows differ in length.")
    for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS:
        value = source.rho.get(b)
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(f"S4: UK firm pay by size rho for {b} is {value!r}.")
    employees, _ = _employees_and_sections(pay_rows)
    groups = uk_firm_pay_by_size_groups(pay_rows, paybill_source)
    status = firms["ons_legal_status"].to_numpy().astype(np.int64)
    w = firms["firm_weight"].to_numpy(dtype=np.float64)
    paybill = firms["firm_paybill"].to_numpy(dtype=np.float64)
    ids = firms["source_firm_id"].to_numpy()
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("UK firm firm_weight must be non-negative and finite.")
    public = np.isin(status, UK_FIRM_PAY_BY_SIZE_PUBLIC_STATUSES)
    keyed = (~public) & (employees >= 1)
    bpe_band = uk_firm_employee_size_bands(employees)
    ashe_band = np.array(
        [UK_FIRM_PAY_BY_SIZE_BAND_MAP.get(b, "") for b in bpe_band], dtype=object
    )
    unmapped = keyed & (ashe_band == "")
    if unmapped.any():
        raise ValueError(
            f"S4: UK firm pay by size: {int(unmapped.sum())} keyed rows have an "
            "unmapped band."
        )
    rho = np.array([source.rho[b] if b else 1.0 for b in ashe_band], dtype=np.float64)
    phi = np.ones(len(firms), dtype=np.float64)
    group_records: dict[str, Any] = {}
    for g in sorted(set(groups[keyed])):
        rows = np.flatnonzero(keyed & (groups == g))
        wn = w[rows] * employees[rows]
        numerator = math.fsum(wn)
        denominator = math.fsum(wn * rho[rows])
        if not math.isfinite(denominator) or denominator <= 0:
            raise ValueError(
                f"S4: UK firm pay by size group {g} denominator {denominator!r}."
            )
        k = numerator / denominator
        factor = k * rho[rows]
        factor[np.abs(factor - 1.0) <= _PHI_SNAP] = 1.0
        phi[rows] = factor
        before = math.fsum(w[rows] * paybill[rows])
        after = math.fsum(w[rows] * (paybill[rows] * factor))
        group_records[str(g)] = {
            "k": k,
            "k_rows": int(rows.size),
            "k_weight": math.fsum(w[rows]),
            "k_employees": numerator,
            "paybill_before": before,
            "paybill_after": after,
            "residual": 0.0 if before == 0 else (after - before) / before,
        }
    band_records: dict[str, Any] = {}
    for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS:
        rows = np.flatnonzero(keyed & (ashe_band == b))
        band_records[b] = {
            "rho": source.rho[b],
            "k_rows": int(rows.size),
            "k_weighted_employees": math.fsum(w[rows] * employees[rows]),
            "phi_min": float(phi[rows].min()) if rows.size else None,
            "phi_max": float(phi[rows].max()) if rows.size else None,
        }
    keyed_rows = np.flatnonzero(keyed)
    if keyed_rows.size:
        low = keyed_rows[np.lexsort((ids[keyed_rows], phi[keyed_rows]))[0]]
        high = keyed_rows[np.lexsort((ids[keyed_rows], -phi[keyed_rows]))[0]]
        extremes = {
            "phi_min": float(phi[low]),
            "phi_min_source_firm_id": int(ids[low]),
            "phi_max": float(phi[high]),
            "phi_max_source_firm_id": int(ids[high]),
        }
    else:
        extremes = {"phi_min": None, "phi_max": None}
    record = {
        "status": UK_FIRM_PAY_BY_SIZE_STATUS,
        "role": "input (post-solve pay level)",
        "level": (
            "ASHE enterprise size band (7) within pay-level group (SIC section); "
            "non-public rows (statuses 1-4, 7)"
        ),
        "method": UK_FIRM_PAY_BY_SIZE_METHOD,
        "hook": "after assign_uk_firm_paybill, before the pay distribution",
        "supersedes": (
            "uk_firm_paybill.method and uk_firm_paybill_fallback_counts describe "
            "the section-mean paybill before T5's factor; the fallback counts "
            "recompute that paybill and are unchanged"
        ),
        "source_file": source.file,
        "source_sha256": source.sha256,
        "window": list(UK_FIRM_PAY_BY_SIZE_WINDOW),
        "rho": dict(source.rho),
        "ratios": {b: dict(source.ratios[b]) for b in UK_FIRM_PAY_BY_SIZE_ASHE_BANDS},
        "mapping": dict(UK_FIRM_PAY_BY_SIZE_BAND_MAP),
        "groups": group_records,
        "bands": band_records,
        "k_rows": int(keyed_rows.size),
        "changed_rows": int(np.count_nonzero(phi != 1.0)),
        "u_rows": int(np.count_nonzero(public)),
        "u": "untouched",
        **extremes,
        "phi_snap": _PHI_SNAP,
        "draws": "none",
        "weights": "unchanged",
        "headcounts": "unchanged",
        "targets": "none added",
    }
    if source.post_hoc is not None:
        record["post_hoc"] = source.post_hoc
        record["window_unstable"] = list(source.window_unstable)
    return phi, record


def apply_uk_firm_pay_by_size(
    firms: pd.DataFrame,
    pay_rows: pd.DataFrame,
    paybill_source: UKFirmPaybillSource,
    source: UKFirmPayBySizeSource,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``(firms with firm_paybill x phi, record)``; nothing else changes."""

    phi, record = uk_firm_pay_by_size_factors(firms, pay_rows, paybill_source, source)
    paybill = firms["firm_paybill"].to_numpy(dtype=np.float64)
    new = np.where(phi == 1.0, paybill, paybill * phi)
    return firms.assign(firm_paybill=new), record

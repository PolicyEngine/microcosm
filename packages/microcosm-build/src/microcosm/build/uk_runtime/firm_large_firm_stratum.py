"""UK firm large-firm stratum: every body of 250+ staff as its own record (opt-in).

The re-baseline rule (``rebaseline-seal.part1.md``, sections 1 to 3) builds
every ONS UK Business 2025 Table 12 body with 250 or more staff (11,410 at
2025) as a record at weight 1, from published cells only. The stratum never
enters the solve: the rest of the table is drawn with ONS's 250+ column set to
nil and solved to the targets the stratum leaves over (section 4).

:func:`build_uk_firm_large_firm_stratum` is the rule, a pure function of the
published tables and the spread of private turnover per head. It reads no
seed: its shuffles use fixed keys (``UK_FIRM_LARGE_FIRM_STRATUM_KEYS``), so
the stratum is the same on every build seed. It is a line-by-line port of the
paper reference script (``paper/stratum.py``, sha256 ``1209ea3a...1549800``),
with the script's literals read from the tables they come from where a table
holds them; ``tests/engine_free/uk/test_uk_firm_large_firm_stratum_paper.py``
runs both on the same made-up cells and checks they agree record for record.

- **Private bodies** (statuses 1 to 4): each Table 12 group's count is split
  over BPE sections and bands (250-499, 500+) by BPE Table 5, then over
  divisions by Table 6, by largest remainder. Staff: BPE's national means at
  250-499 and 500-999; exactly BPE's 1,970 bodies at 1,000+, set by one common
  factor on each cell's Pareto odds and largest remainder; the 1,000+ bodies
  share what is left of the cell's jobs as equal slices of a Pareto capped at
  500,000. Statuses 1 to 4 take Table 12's counts in a fixed shuffled order.
- **Public bodies** (statuses 5, 6): staff from ONS public sector employment
  (the status x class split that meets both pins and the class levels, less
  the units under 250), a lognormal from 250 whose one spread makes BPE's 790
  bodies at 1,000+; divisions in proportion to ONS's 250+ count less the
  private bodies.
- **Non-profit bodies** (status 7): BPE Table 2's three bands and means; the
  265 largest follow ONS's counts above 50 million pounds.
- **Turnover:** private bodies get staff times BPE turnover per head, times
  a lognormal spread, scaled to each BPE cell and Table 5 section x band, with
  ONS's 50 million pound count per group as a cap; section K keeps today's 5
  to 50 million pound draw. Public and non-profit bodies take ONS's turnover
  slots by staff rank, scaled above 50 million pounds to BPE Table 2.
- **Registration:** no draw. A division's share is HMRC's registered traders
  (scaled as the solve scales them) over ONS's firms above 100,000 pounds, at
  most 1, spaced evenly down the turnover order within division and class.

Turnover is in thousands of pounds. ``turnover_k`` is full turnover;
``vat_base_k`` is the VAT base, at most 50 million pounds. The stratum's
input costs are its section's supply-use ratio times the VAT base.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections
from microcosm.build.uk_runtime.firm_universe import (
    EMPLOYMENT_BAND_NAMES,
    HMRC_BAND_NAMES,
)

__all__ = [
    "UK_FIRM_BPE_LARGE_FILE",
    "UK_FIRM_LARGE_FIRM_STRATUM_ID_START",
    "UK_FIRM_LARGE_FIRM_STRATUM_KEYS",
    "UK_FIRM_LARGE_FIRM_STRATUM_STAFF_CAP",
    "UK_FIRM_LARGE_FIRM_STRATUM_STATUS",
    "UK_FIRM_LARGE_FIRM_STRATUM_VAT_BASE_CAP_K",
    "UKFirmBPELargeSource",
    "UKFirmLargeFirmStratum",
    "UKFirmLargeFirmStratumInputs",
    "build_uk_firm_large_firm_stratum",
    "read_uk_firm_bpe_large_source",
    "uk_firm_large_firm_government_band_means",
    "UK_FIRM_LARGE_FIRM_STRATUM_HOLD_FACTOR_BOUNDS",
    "UK_FIRM_LARGE_FIRM_STRATUM_HOLD_MAX_JOBS",
    "hold_uk_firm_large_firm_stratum_public_staff",
    "uk_firm_large_firm_stratum_final_stop",
    "UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE",
    "net_uk_firm_large_firm_stratum_rd_credit",
    "uk_firm_large_firm_stratum_hmrc_band_index",
    "uk_firm_large_firm_stratum_input_checks",
    "uk_firm_large_firm_stratum_leftover_values",
    "uk_firm_large_firm_stratum_rest_ons_turnover",
    "uk_firm_large_firm_stratum_stops",
    "uk_firm_large_firm_stratum_target_parts",
]

#: The extracted BPE 2025 Tables 2, 5 and 6 rows at 250+ in a source directory.
UK_FIRM_BPE_LARGE_FILE = "bpe_large_bands.csv"
UK_FIRM_BPE_LARGE_COLUMNS = (
    "table",
    "key",
    "band",
    "businesses",
    "employment_thousand",
    "turnover_million",
)
#: Receipt status of the stratum: built from published cells by an assumed rule.
UK_FIRM_LARGE_FIRM_STRATUM_STATUS = "assumed"
#: The fixed generator keys of the stratum's shuffles. None is the build seed.
UK_FIRM_LARGE_FIRM_STRATUM_KEYS: Mapping[str, int] = MappingProxyType(
    {
        "non_private_divisions": 2112,
        "public_groups": 2113,
        "non_profit_groups": 2114,
        "private_turnover": 2115,
        "private_status": 2116,
    }
)
#: The Pareto cap on a body's staff: the cap already in the code
#: (``firm_generation.LARGE_EMPLOYMENT_CAP``).
UK_FIRM_LARGE_FIRM_STRATUM_STAFF_CAP = 500_000
#: The VAT base's cap, thousands of pounds: ``firm_turnover`` is at most this.
UK_FIRM_LARGE_FIRM_STRATUM_VAT_BASE_CAP_K = 50_000.0
#: Stratum records' ``firm_id`` and ``source_firm_id`` are this plus 1, 2, ...:
#: a fixed block, so the stratum's ids are the same on every seed.
UK_FIRM_LARGE_FIRM_STRATUM_ID_START = 1_000_000_000
#: A BPE Table 6 division cell is used on its own from this many businesses.
_MIN_DIVISION_BUSINESSES = 25
#: A cell's 1,000+ bodies must average at least this many staff.
_MIN_TOP_BAND_MEAN = 1250
#: Government units in ONS's 0-4 band are taken at this many staff each.
_GOVERNMENT_SMALLEST_BAND_MEAN = 2.0
#: Input ratio of a section the supply-use tables do not centre.
_DEFAULT_INPUT_RATIO = 0.6
#: ONS turnover bands of the division table, thousands of pounds.
_ONS_TURNOVER_BANDS: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "0-49": (0, 50),
        "50-99": (50, 100),
        "100-249": (100, 250),
        "250-499": (250, 500),
        "500-999": (500, 1000),
        "1000-4999": (1000, 5000),
        "5000+": (5000, 50000),
    }
)
#: ONS Table 13 turnover bands, top first, with their edges (thousands).
_STATUS_TURNOVER_BANDS = (
    ("50000+", 50000, None),
    ("10000-49999", 10000, 50000),
    ("5000-9999", 5000, 10000),
    ("2000-4999", 2000, 5000),
    ("1000-1999", 1000, 2000),
    ("500-999", 500, 1000),
    ("250-499", 250, 500),
    ("100-249", 100, 250),
    ("50-99", 50, 100),
    ("0-49", 1, 50),
)
#: ONS employment bands under 250 whose government units the public staff net.
_SMALL_EMPLOYMENT_BANDS = ("0-4", "5-9", "10-19", "20-49", "50-99", "100-249")
#: BPE Table 2 government bands that make each ONS band under 250.
_GOVERNMENT_BPE_BANDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "5-9": ("5 to 9",),
        "10-19": ("10 to 19",),
        "20-49": ("20 to 49",),
        "50-99": ("50 to 99",),
        "100-249": ("100 to 199", "200 to 249"),
    }
)
#: HMRC turnover band upper edges above the threshold, thousands of pounds.
_HMRC_UPPER_EDGES = (150, 300, 500, 1000, 10000)
_SECTIONS = (
    (1, 3, "A"),
    (5, 9, "B"),
    (10, 33, "C"),
    (35, 35, "D"),
    (36, 39, "E"),
    (41, 43, "F"),
    (45, 47, "G"),
    (49, 53, "H"),
    (55, 56, "I"),
    (58, 63, "J"),
    (64, 66, "K"),
    (68, 68, "L"),
    (69, 75, "M"),
    (77, 82, "N"),
    (84, 84, "O"),
    (85, 85, "P"),
    (86, 88, "Q"),
    (90, 93, "R"),
    (94, 96, "S"),
    (97, 98, "T"),
    (99, 99, "U"),
)
_Z = NormalDist().inv_cdf


@dataclass(frozen=True)
class UKFirmBPELargeSource:
    """BPE 2025 Tables 2, 5 and 6 at 250+, as published strings, and its hash."""

    frame: pd.DataFrame
    file: str
    sha256: str


def read_uk_firm_bpe_large_source(directory: str | Path) -> UKFirmBPELargeSource:
    """Read ``UK_FIRM_BPE_LARGE_FILE`` (``tests/fixtures/uk/firm_bpe_large_2025``).

    Cells stay strings: ``c`` (disclosive) and ``x`` (not available) are kept
    as published.
    """

    path = Path(directory) / UK_FIRM_BPE_LARGE_FILE
    payload = path.read_bytes()
    frame = pd.read_csv(path, dtype=str)
    if tuple(frame.columns) != UK_FIRM_BPE_LARGE_COLUMNS:
        raise ValueError(
            f"{UK_FIRM_BPE_LARGE_FILE} columns must be {list(UK_FIRM_BPE_LARGE_COLUMNS)}."
        )
    return UKFirmBPELargeSource(
        frame=frame,
        file=UK_FIRM_BPE_LARGE_FILE,
        sha256=hashlib.sha256(payload).hexdigest(),
    )


@dataclass(frozen=True)
class UKFirmLargeFirmStratumInputs:
    """The published tables the stratum is built from.

    The frames are read as strings, as the paper script reads them:
    ``table12`` (ONS Table 12, ``ons_legal_status_employment.csv``),
    ``status_turnover`` (ONS turnover bands by legal status,
    ``ons_legal_status_turnover.csv``), ``ons_turnover`` and
    ``ons_employment`` (the ONS division tables), ``bpe_large``
    (``UK_FIRM_BPE_LARGE_FILE``) and ``hmrc_population_sector`` (HMRC
    registered traders by trade sector, column ``vintage``).
    ``sut_input_ratio`` maps a SIC section to its supply-use input ratio;
    ``hmrc_band_counts`` are HMRC's eight registered-trader band counts in
    ``firm_universe.HMRC_BAND_NAMES`` order; ``public_headcount`` ONS's Table 1
    pins by status (5, 6), ``public_class_targets`` the T4a class levels
    (O, P, Q, other), and ``government_band_means`` the staff per government
    unit in each ONS band under 250.
    """

    table12: pd.DataFrame
    status_turnover: pd.DataFrame
    ons_turnover: pd.DataFrame
    ons_employment: pd.DataFrame
    bpe_large: pd.DataFrame
    hmrc_population_sector: pd.DataFrame
    sut_input_ratio: Mapping[str, float]
    hmrc_band_counts: tuple[float, ...]
    public_headcount: Mapping[int, float]
    public_class_targets: Mapping[str, float]
    government_band_means: Mapping[str, float]
    vintage: str = "2024-25"


def uk_firm_large_firm_government_band_means(
    bpe_size_bands: pd.DataFrame,
) -> dict[str, float]:
    """Staff per government unit in each ONS band under 250, from BPE Table 2.

    ``bpe_size_bands`` is ``firm_bpe_2025``'s ``bpe_size_bands.csv``. ONS's
    0-4 band is taken at ``_GOVERNMENT_SMALLEST_BAND_MEAN`` (2.0), as the rule
    sets it; the others are BPE's central and local government employment
    over businesses in the same bands.
    """

    rows = bpe_size_bands[
        (bpe_size_bands["table"] == "Table 2")
        & (bpe_size_bands["sector"] == "central_and_local_government")
    ].set_index("size_band")
    means = {"0-4": _GOVERNMENT_SMALLEST_BAND_MEAN}
    for band, labels in _GOVERNMENT_BPE_BANDS.items():
        employment = sum(float(rows.loc[x, "employment_thousand"]) for x in labels)
        businesses = sum(float(rows.loc[x, "business_number"]) for x in labels)
        means[band] = employment * 1e3 / businesses
    return means


@dataclass(frozen=True)
class UKFirmLargeFirmStratum:
    """The stratum's records and what the build needs from the rule.

    ``rows``, one per body in the rule's order: ``industry_group``,
    ``division``, ``kind`` (``P`` private, else the status as text),
    ``staff``, ``bpe_band`` (``250-499``/``500+`` for private bodies),
    ``ons_legal_status``, ``section``, ``turnover_k`` (full),
    ``vat_base_k`` (at most 50 million pounds), ``input_ratio`` and
    ``registered``. ``ons_take`` counts the bodies in each ONS division x
    turnover band of their full turnover; ``registration_share`` is each
    division's share; ``traders`` HMRC's registered traders by division,
    scaled to the band total; ``moved_under_cap`` the private bodies per group
    set just under 50 million pounds by ONS's cap.
    """

    rows: pd.DataFrame
    spread: float
    ons_take: pd.DataFrame
    registration_share: Mapping[int, float]
    traders: Mapping[int, float]
    moved_under_cap: Mapping[str, int]
    record: Mapping[str, Any] = field(default_factory=dict)


def _section(d: int) -> str | None:
    for lo, hi, s in _SECTIONS:
        if lo <= d <= hi:
            return s
    return None


def _bpe_section(d: int) -> str | None:
    s = _section(d)
    return "BDE" if s in "BDE" else s


def _largest_remainder(total: float, share: Any) -> np.ndarray:
    """Largest remainder; ties to the first cell."""

    share = np.asarray(share, float)
    x = total * share / share.sum()
    n = np.floor(x).astype(int)
    n[np.argsort(-(x - n), kind="stable")[: int(total) - n.sum()]] += 1
    return n


def _pareto_slices(n: int, lo: float, hi: float, mean: float) -> np.ndarray:
    """``n`` equal slices of a density ~ x^-(a+1) on [lo, hi] with that mean."""

    if n == 0:
        return np.empty(0)

    def quant(q: np.ndarray, a: float) -> np.ndarray:
        if abs(a) < 1e-9:
            return lo * (hi / lo) ** q
        u, v = lo**-a, hi**-a
        return (u - q * (u - v)) ** (-1 / a)

    def m(a: float) -> float:
        q = np.linspace(0, 1, 20001)[:-1] + 0.5 / 20000
        return quant(q, a).mean()

    low, high = -30.0, 30.0
    for _ in range(80):
        c = (low + high) / 2
        if m(c) > mean:
            low = c
        else:
            high = c
    q = (np.arange(n * 400) + 0.5) / (n * 400)
    x = quant(q, low).reshape(n, 400).mean(1)
    return x * mean / x.mean()


def _lognormal_slices(n: int, lo: float, mean: float, sd: float) -> np.ndarray:
    """``n`` equal slices of a lognormal left-truncated at ``lo``, with that mean."""

    nd = NormalDist()
    q = (np.arange(n * 100) + 0.5) / (n * 100)

    def x(mu: float) -> np.ndarray:
        p0 = nd.cdf((math.log(lo) - mu) / sd)
        return np.exp(
            mu + sd * np.array([_Z(min(p0 + t * (1 - p0), 1 - 1e-12)) for t in q])
        )

    low, high = -5.0, 14.0
    for _ in range(45):
        c = (low + high) / 2
        if x(c).mean() > mean:
            high = c
        else:
            low = c
    return x(low).reshape(n, 100).mean(1)


def _number(value: str) -> float | None:
    return float(value) if value not in "cx" else None


class _Tables:
    """The inputs, parsed as the paper script parses its files."""

    def __init__(self, inputs: UKFirmLargeFirmStratumInputs) -> None:
        t12 = inputs.table12.copy()
        ts = inputs.status_turnover.copy()
        for t in (t12, ts):
            t["enterprises"] = t.enterprises.astype(float)
            t["legal_status"] = t.legal_status.astype(int)
        self.t12 = t12
        self.groups = sorted(t12.industry_group.unique())
        self.group_range = {
            g: tuple(int(x) for x in (g.split("-") * 2)[:2]) for g in self.groups
        }
        self.n12 = {
            (g, s): int(v)
            for g, s, v in t12[t12.employment_band == "250+"][
                ["industry_group", "legal_status", "enterprises"]
            ].itertuples(index=False)
        }
        self.ts = {
            (g, s, b): v
            for g, s, b, v in ts[
                ["industry_group", "legal_status", "turnover_band", "enterprises"]
            ].itertuples(index=False)
        }
        oe, ot = (
            x[x["SIC Code"].fillna("").str.strip().str.isdigit()]
            .assign(d=lambda y: y["SIC Code"].astype(int))
            .set_index("d")
            for x in (inputs.ons_employment, inputs.ons_turnover)
        )
        self.ot = ot[list(_ONS_TURNOVER_BANDS)].astype(float)
        self.ons250 = oe["250+"].astype(float)
        self.oe = oe
        self.bpe = {
            (t, k, w): (
                _number(n),
                None if _number(e) is None else _number(e) * 1e3,
                None if _number(v) is None else _number(v) * 1e3,
            )
            for t, k, w, n, e, v in inputs.bpe_large.itertuples(index=False)
        }
        self.sut = dict(inputs.sut_input_ratio)
        hp = inputs.hmrc_population_sector
        self.hp = {
            int(r["Trade_Sector"]): float(r[inputs.vintage])
            for _, r in hp.iterrows()
            if str(r["Trade_Sector"]).strip().isdigit()
        }
        hb = [float(v) for v in inputs.hmrc_band_counts]
        scale = sum(hb) / sum(self.hp.values())
        self.traders = {d: v * scale for d, v in self.hp.items()}
        big100 = self.ot[["100-249", "250-499", "500-999", "1000-4999", "5000+"]].sum(
            axis=1
        )
        self.reg_share = {
            d: min(1.0, self.traders.get(d, 0) / big100[d]) if big100[d] else 1.0
            for d in self.ot.index
        }

    def group(self, d: int) -> str:
        return next(
            g
            for g in self.groups
            if self.group_range[g][0] <= d <= self.group_range[g][1]
        )

    def table2(self, key: str, band: str) -> tuple[float, float, float]:
        n, e, v = self.bpe[("2", key, band)]
        return n, e, v

    def cell(self, d: int, w: str, what: int) -> float | None:
        """BPE employment (1) or turnover (2) per business or per head."""

        bpe = self.bpe
        s = _bpe_section(d)
        ds = [x for x in self.ot.index if _bpe_section(x) == s]

        def own(x: int) -> Any:
            c = bpe.get(("6", f"{x:02d}", w))
            return (
                c and c[0] >= _MIN_DIVISION_BUSINESSES and c[1] and (what == 1 or c[2])
            )

        if own(d):
            c = bpe["6", f"{d:02d}", w]
            return (c[1] / c[0]) if what == 1 else c[2] / c[1]
        sec_cell = bpe.get(("5", s, w)) or bpe["5", "all", w]
        if what == 2 and sec_cell[2] is None:
            return None
        u = [bpe["6", f"{x:02d}", w] for x in ds if own(x)]
        n, e, v = (
            sec_cell[0] - sum(c[0] for c in u),
            sec_cell[1] - sum(c[1] for c in u),
            (sec_cell[2] or 0) - sum(c[2] or 0 for c in u),
        )
        if n <= 0 or e <= 0 or (what == 2 and v <= 0):
            n, e, v = sec_cell[0], sec_cell[1], sec_cell[2] or 0
        return e / n if what == 1 else v / e


def _private_rows(tb: _Tables) -> tuple[list[tuple], dict[str, Any]]:
    """Private bodies by group, division and band, and their staff."""

    bpe = tb.bpe
    _, e250, _ = tb.table2("private", "250-499")
    n250, _, _ = tb.table2("private", "250-499")
    n500, e500, _ = tb.table2("private", "500-999")
    n1000 = tb.table2("private", "1000+")[0]
    m250, m500 = e250 / n250, e500 / n500
    rows: list[tuple] = []
    cells5: list[tuple] = []
    for g in tb.groups:
        st = {s: tb.n12.get((g, s), 0) for s in (1, 2, 3, 4)}
        n = sum(st.values())
        if not n:
            continue
        ds = [d for d in tb.ot.index if tb.group(d) == g]
        secs = sorted(
            {_bpe_section(d) for d in ds},
            key=lambda x, ds=ds: min(d for d in ds if _bpe_section(d) == x),
        )
        cs = [
            (x, w)
            for x in secs
            for w in ("250-499", "500+")
            if (bpe.get(("5", x, w)) or (0,))[0]
        ] or [(secs[0], "500+")]

        def inside(x: str, w: str, ds: list[int] = ds) -> list[int]:
            return [
                d
                for d in ds
                if _bpe_section(d) == x and (bpe.get(("6", f"{d:02d}", w)) or (0,))[0]
            ] or [ds[0]]

        def whole(x: str, ds: list[int] = ds) -> bool:
            return all(d in ds for d in tb.ot.index if _bpe_section(d) == x)

        size = [
            bpe["5", x, w][0]
            if ("5", x, w) in bpe and whole(x)
            else sum((bpe.get(("6", f"{d:02d}", w)) or (1,))[0] for d in inside(x, w))
            for x, w in cs
        ]
        c, k = [], []
        for (x, w), m in zip(cs, _largest_remainder(n, size), strict=True):
            dd = inside(x, w)
            c += [(d, w) for d in dd]
            k += list(
                _largest_remainder(
                    m, [(bpe.get(("6", f"{d:02d}", w)) or (1,))[0] for d in dd]
                )
            )
        for (d, w), m in zip(c, k, strict=True):
            if m and w == "500+":
                cells5.append((g, d, m, tb.cell(d, w, 1)))
            elif m:
                rows += [(g, d, "P", x, w) for x in _pareto_slices(m, 250, 499, m250)]

    def odds(theta: float) -> np.ndarray:
        p = np.array([2 ** -(m / (m - 500)) for *_, m in cells5])
        o = theta * p / (1 - p)
        p = o / (1 + o)
        lim = np.array([(m - m500) / (_MIN_TOP_BAND_MEAN - m500) for *_, m in cells5])
        return np.clip(np.minimum(p, lim), 0, 1)

    low, high = 0.01, 100.0
    for _ in range(80):
        c = math.sqrt(low * high)
        if (odds(c) * [x[2] for x in cells5]).sum() > n1000:
            high = c
        else:
            low = c
    room5 = np.array(
        [
            int(
                math.floor(
                    min(1.0, max(0.0, (m - m500) / (_MIN_TOP_BAND_MEAN - m500))) * n
                    + 1e-9
                )
            )
            for *_, n, m in cells5
        ]
    )
    want5 = odds(low) * np.array([x[2] for x in cells5])
    k5p = np.minimum(np.floor(want5).astype(int), room5)
    for i in np.argsort(
        -np.where(k5p < room5, want5 - np.floor(want5), -1), kind="stable"
    )[: int(n1000) - k5p.sum()]:
        k5p[i] += 1
    if k5p.sum() != n1000 or not (k5p <= room5).all():
        raise ValueError(
            f"the 1,000+ split cannot place exactly {int(n1000)} private bodies "
            f"(placed {int(k5p.sum())})"
        )
    for (g, d, n, m), n1 in zip(cells5, k5p, strict=True):
        n1 = int(n1)
        n0 = n - n1
        rows += [(g, d, "P", x, "500+") for x in _pareto_slices(n0, 500, 999, m500)]
        if n1:
            rows += [
                (g, d, "P", x, "500+")
                for x in _pareto_slices(
                    n1,
                    1000,
                    UK_FIRM_LARGE_FIRM_STRATUM_STAFF_CAP,
                    (n * m - n0 * m500) / n1,
                )
            ]
    record = {
        "theta": float(low),
        "top_band_private_bodies": int(k5p.sum()),
        "lowest_500_plus_cell_mean_staff": (
            float(min(x[3] for x in cells5)) if cells5 else None
        ),
    }
    return rows, record


def _public_class(g: str) -> str:
    return {"84": "O", "85": "P", "86-88": "Q"}.get(g, "other")


def _public_staff(
    tb: _Tables, inputs: UKFirmLargeFirmStratumInputs
) -> tuple[dict[tuple[int, str], np.ndarray], dict[str, Any]]:
    """Statuses 5 and 6: staff per status x class, before divisions."""

    groups, t12 = tb.groups, tb.t12
    bt = dict(inputs.government_band_means)
    pin = {int(s): float(v) for s, v in inputs.public_headcount.items()}
    ctar = {k: float(inputs.public_class_targets[k]) for k in ("O", "P", "Q", "other")}
    gov = [tb.table2("government", b) for b in ("250-499", "500-999", "1000+")]
    gov_jobs, gov_bodies = sum(x[1] for x in gov), sum(x[0] for x in gov)
    gov_top = gov[2][0]
    small, seed = {}, {}
    for s in (5, 6):
        for k in ctar:
            gs = [g for g in groups if _public_class(g) == k]
            small[s, k] = sum(
                t12[
                    (t12.industry_group.isin(gs))
                    & (t12.legal_status == s)
                    & (t12.employment_band == e)
                ].enterprises.sum()
                * m
                for e, m in ((e, bt[e]) for e in _SMALL_EMPLOYMENT_BANDS)
            )
            seed[s, k] = (
                small[s, k]
                + sum(tb.n12.get((g, s), 0) for g in gs) * gov_jobs / gov_bodies
            )
    x = dict(seed)
    for _ in range(2000):
        for s in pin:
            f = pin[s] / sum(x[s, k] for k in ctar)
            x.update({(s, k): x[s, k] * f for k in ctar})
        for k in ctar:
            f = ctar[k] / (x[5, k] + x[6, k])
            x.update({(s, k): x[s, k] * f for s in pin})
    pub = {}
    for s in (5, 6):
        for k in ctar:
            pub[s, k] = (
                sum(tb.n12.get((g, s), 0) for g in groups if _public_class(g) == k),
                x[s, k] - small[s, k],
            )

    def pubstaff(sd: float) -> dict[tuple[int, str], np.ndarray]:
        return {
            c: _lognormal_slices(n, 250, j / n, sd) for c, (n, j) in pub.items() if n
        }

    low, high = 0.3, 2.5
    sd = (low + high) / 2
    for _ in range(22):
        sd = (low + high) / 2
        n1 = sum((v >= 1000).sum() for v in pubstaff(sd).values())
        if n1 > gov_top:
            low = sd
        else:
            high = sd
    record = {
        "public_spread": float(sd),
        "public_jobs_by_status_class": {
            f"{s}/{k}": {
                "bodies": int(n),
                "jobs": float(j),
                "units_under_250_jobs": float(small[s, k]),
            }
            for (s, k), (n, j) in pub.items()
        },
        "public_fit": {f"{s}/{k}": float(v) for (s, k), v in x.items()},
    }
    return pubstaff(sd), record


def build_uk_firm_large_firm_stratum(
    inputs: UKFirmLargeFirmStratumInputs, *, spread: float
) -> UKFirmLargeFirmStratum:
    """The stratum at ``spread`` (the log-sd of private turnover per head).

    Reads no seed and no rules: VAT is left to the build's rules. Raises
    ``ValueError`` when Table 12's counts at 250+ are not met exactly or the
    1,000+ split cannot place BPE's count; the build's other stops are
    :func:`uk_firm_large_firm_stratum_stops` and
    :func:`uk_firm_large_firm_stratum_input_checks`.
    """

    spread = float(spread)
    if not math.isfinite(spread) or spread < 0:
        raise ValueError("The large-firm stratum's spread must be finite and >= 0.")
    keys = UK_FIRM_LARGE_FIRM_STRATUM_KEYS
    tb = _Tables(inputs)
    groups, n12, ts, ot = tb.groups, tb.n12, tb.ts, tb.ot
    rows, record = _private_rows(tb)
    ps, public_record = _public_staff(tb, inputs)
    record.update(public_record)

    priv_d = pd.Series([r[1] for r in rows]).value_counts()
    rem = {d: max(tb.ons250[d] - priv_d.get(d, 0), 0) for d in ot.index}

    def spread_divisions(g: str, s: int, staff: np.ndarray) -> list[tuple]:
        """Divisions for a group's non-private bodies: ONS's 250+ less private."""

        ds = [d for d in ot.index if tb.group(d) == g]
        w = [rem[d] for d in ds]
        k = _largest_remainder(
            len(staff), w if sum(w) else [tb.ons250[d] + 1e-9 for d in ds]
        )
        dd = np.repeat(ds, k)
        perm = np.random.default_rng(
            [keys["non_private_divisions"], s, tb.group_range[g][0]]
        ).permutation(len(dd))
        return [
            (g, int(d), s, float(x), "") for d, x in zip(dd[perm], staff, strict=False)
        ]

    for (s, k), v in ps.items():
        gs = [g for g in groups if _public_class(g) == k and n12.get((g, s), 0)]
        owner = np.repeat(gs, [n12[g, s] for g in gs])
        owner = owner[
            np.random.default_rng([keys["public_groups"], s, ord(k[0])]).permutation(
                len(owner)
            )
        ]
        for g in gs:
            rows += spread_divisions(g, s, v[owner == g])

    # Non-profit bodies (7): BPE Table 2's bands; the largest follow ONS's
    # counts above 50 million pounds.
    np_bands = [tb.table2("nonprofit", b) for b in ("1000+", "500-999", "250-499")]
    np_total = sum(x[0] for x in np_bands)
    g7 = [g for g in groups if n12.get((g, 7), 0)]
    n7 = np.array([n12[g, 7] for g in g7])
    total7 = n7.sum()

    def capped(total: int, w: Any, cap: np.ndarray) -> np.ndarray:
        k = np.zeros(len(cap), int)
        w = np.array(w, float)
        while total - k.sum() > 0 and (w * (cap - k)).sum() > 0:
            k = np.minimum(cap, k + _largest_remainder(total - k.sum(), w * (k < cap)))
        return k

    k1 = capped(
        round(total7 * np_bands[0][0] / np_total),
        [ts.get((g, 7, "50000+"), 0) for g in g7],
        n7,
    )
    k5 = capped(round(total7 * np_bands[1][0] / np_total), n7 - k1, n7 - k1)
    p1 = _pareto_slices(
        k1.sum(),
        1000,
        UK_FIRM_LARGE_FIRM_STRATUM_STAFF_CAP,
        np_bands[0][1] / np_bands[0][0],
    )
    p5 = _pareto_slices(k5.sum(), 500, 999, np_bands[1][1] / np_bands[1][0])
    p2 = _pareto_slices(
        total7 - k1.sum() - k5.sum(), 250, 499, np_bands[2][1] / np_bands[2][0]
    )
    for i, v in enumerate((p1, p5, p2)):
        k = (k1, k5, n7 - k1 - k5)[i]
        owner = np.repeat(g7, k)[
            np.random.default_rng([keys["non_profit_groups"], i]).permutation(k.sum())
        ]
        for g in g7:
            rows += spread_divisions(g, 7, v[owner == g])
    record["non_profit_top_band_by_group"] = {
        g: int(n) for g, n in zip(g7, k1, strict=True)
    }

    frame = pd.DataFrame(rows, columns=["g", "d", "s", "staff", "w"])
    frame["status"] = 0
    for g in groups:
        # Private bodies take Table 12's statuses 1-4 in a fixed shuffled
        # order: nothing on disk links status to size at 250+.
        i = frame.index[(frame.g == g) & (frame.s == "P")]
        lab = np.repeat([1, 2, 3, 4], [n12.get((g, s), 0) for s in (1, 2, 3, 4)])
        if len(lab) != len(i):
            raise ValueError(f"group {g}: private bodies do not meet Table 12")
        frame.loc[i, "status"] = (
            lab[
                np.random.default_rng(
                    [keys["private_status"], tb.group_range[g][0]]
                ).permutation(len(lab))
            ]
            if len(i)
            else 0
        )
    frame.loc[frame.s != "P", "status"] = frame.s[frame.s != "P"].astype(int)
    if frame.groupby(["g", "status"]).size().to_dict() != {
        k: v for k, v in n12.items() if v
    }:
        raise ValueError("The large-firm stratum does not meet Table 12's counts.")
    frame["staff"] = frame.staff.round()
    frame["sec"] = frame.d.map(_section)

    # Turnover.
    def slot_turnover(sub: pd.DataFrame, total: float) -> pd.Series:
        """Statuses 5-7: staff rank takes ONS's turnover slots from the top."""

        out = pd.Series(0.0, index=sub.index)
        top: list[Any] = []
        for (g, s), q in sub.groupby(["g", "s"]):
            idx = list(q.sort_values("staff", ascending=False, kind="stable").index)
            i = 0
            for name, lo, hi in _STATUS_TURNOVER_BANDS:
                n = int(min(ts.get((g, s, name), 0), len(idx) - i))
                take = idx[i : i + n]
                i += n
                if not n:
                    continue
                if hi is None:
                    top += take
                else:
                    out[take] = hi * (lo / hi) ** ((np.arange(n) + 0.5) / n)
            if i != len(idx):
                raise ValueError(
                    f"group {g}, status {s}: ONS's turnover bands hold fewer "
                    "bodies than the stratum"
                )
        need = total - out.sum()
        a, b = 0.0, 1e5
        st = sub.staff[top]
        for _ in range(100):
            c = (a + b) / 2
            if np.maximum(50000.0, st * c).sum() > need:
                b = c
            else:
                a = c
        out[top] = np.maximum(50000.0, st * a)
        return out

    moved: dict[str, int] = {}

    def private_turnover(sigma: float) -> pd.Series:
        moved.clear()
        q = frame[frame.s == "P"]
        out = pd.Series(0.0, index=q.index)
        for (d, w), c in q.groupby(["d", "w"]):
            tph = tb.cell(d, w, 2)
            r = np.random.default_rng(
                [keys["private_turnover"], d, 0 if w == "500+" else 1]
            )
            n = len(c)
            if tph is None:
                # Section K: today's 5 to 50 million pound draw.
                out[c.index] = 50000 * (0.1) ** (
                    1 - (c.staff.rank(method="first") - 0.5) / n
                )
                continue
            z = np.array([_Z((i + 0.5) / n) for i in range(n)])[r.permutation(n)]
            x = c.staff * np.exp(sigma * z)
            out[c.index] = x * (c.staff.sum() * tph) / x.sum()
        for (x, w), c in q.groupby([q.d.map(_bpe_section), "w"]):
            # Each section x band keeps BPE Table 5's turnover per head.
            b5 = tb.bpe.get(("5", x, w))
            if b5 and b5[2]:
                out[c.index] *= c.staff.sum() * b5[2] / b5[1] / out[c.index].sum()
        for g, c in q.groupby("g"):
            # No more bodies at 50 million pounds or above than ONS counts
            # for the group: the lowest go to just under it.
            t = out[c.index]
            room = int(sum(ts.get((g, s, "50000+"), 0) for s in (1, 2, 3, 4)))
            top = t[t >= 50000].sort_values(kind="stable")
            if len(top) > room:
                low, keep = top.index[: len(top) - room], top.index[len(top) - room :]
                moved[g] = len(low)
                give = (t[low] - 49999).sum()
                out[low] = 49999.0
                out[keep] *= 1 + give / t[keep].sum()
        return out

    gov = frame.s.isin([5, 6])
    np_ = frame.s == 7
    gov_turnover = sum(
        tb.table2("government", b)[2] for b in ("250-499", "500-999", "1000+")
    )
    np_turnover = sum(x[2] for x in np_bands)
    frame.loc[gov, "T"] = slot_turnover(frame[gov], gov_turnover)
    frame.loc[np_, "T"] = slot_turnover(frame[np_], np_turnover)
    frame.loc[frame.s == "P", "T"] = private_turnover(spread)
    frame["base"] = frame["T"].clip(upper=UK_FIRM_LARGE_FIRM_STRATUM_VAT_BASE_CAP_K)

    # Registration: no draw. Evenly spaced down the turnover rank within a
    # division and class.
    frame["reg"] = False
    for (d, _), q in frame.groupby(["d", frame.s.astype(str)]):
        i = q.sort_values("T", ascending=False, kind="stable").index
        share = tb.reg_share[d]
        r = np.floor((np.arange(len(i)) + 1) * share + 0.5) > np.floor(
            np.arange(len(i)) * share + 0.5
        )
        frame.loc[i, "reg"] = r

    band = pd.cut(
        frame["T"],
        [0, 50, 100, 250, 500, 1000, 5000, 1e12],
        right=False,
        labels=list(_ONS_TURNOVER_BANDS),
    )
    take = pd.crosstab(frame.d, band).reindex(
        index=ot.index, columns=list(_ONS_TURNOVER_BANDS), fill_value=0
    )
    rows_out = pd.DataFrame(
        {
            "industry_group": frame.g.astype(str).to_numpy(),
            "division": frame.d.astype(np.int64).to_numpy(),
            "kind": frame.s.astype(str).to_numpy(),
            "staff": frame.staff.astype(np.float64).to_numpy(),
            "bpe_band": frame.w.astype(str).to_numpy(),
            "ons_legal_status": frame.status.astype(np.int64).to_numpy(),
            "section": frame.sec.astype(str).to_numpy(),
            "turnover_k": frame["T"].astype(np.float64).to_numpy(),
            "vat_base_k": frame.base.astype(np.float64).to_numpy(),
            "input_ratio": frame.sec.map(
                lambda s: tb.sut.get(s, _DEFAULT_INPUT_RATIO)
            ).to_numpy(np.float64),
            "registered": frame.reg.astype(bool).to_numpy(),
        }
    )
    record["spread"] = spread
    record["bodies"] = len(rows_out)
    record["private_bodies"] = int((rows_out.kind == "P").sum())
    record["moved_under_ons_cap"] = dict(moved)
    return UKFirmLargeFirmStratum(
        rows=rows_out,
        spread=spread,
        ons_take=take,
        registration_share=MappingProxyType(dict(tb.reg_share)),
        traders=MappingProxyType(dict(tb.traders)),
        moved_under_cap=MappingProxyType(dict(moved)),
        record=record,
    )


def uk_firm_large_firm_stratum_hmrc_band_index(
    vat_base_k: np.ndarray, threshold_k: float
) -> np.ndarray:
    """HMRC band index (0-7) of the VAT base, as ``map_to_hmrc_band_indices``."""

    edges = np.asarray([0.0, float(threshold_k), *_HMRC_UPPER_EDGES])
    return np.searchsorted(edges, np.asarray(vat_base_k, np.float64), side="left")


def uk_firm_large_firm_stratum_stops(
    stratum: UKFirmLargeFirmStratum, inputs: UKFirmLargeFirmStratumInputs
) -> dict[str, Any]:
    """The rule's stops before any build (section 4), raised as ``ValueError``.

    A negative ONS division x turnover band cell once the stratum is taken
    out; a division with more registered bodies than HMRC's traders; a group
    with more private bodies at 50 million pounds or above than ONS counts.
    Returns the record of what was checked.
    """

    tb = _Tables(inputs)
    rows = stratum.rows
    rest = tb.ot - stratum.ons_take
    negative = [
        (int(d), c, float(tb.ot.loc[d, c]), int(stratum.ons_take.loc[d, c]))
        for d in tb.ot.index
        for c in _ONS_TURNOVER_BANDS
        if rest.loc[d, c] < 0
    ]
    registered = rows[rows.registered].groupby("division").size()
    over_traders = {
        int(d): (round(v), int(registered.get(d, 0)))
        for d, v in stratum.traders.items()
        if d in tb.ot.index and int(registered.get(d, 0)) > round(v)
    }
    private = rows[rows.kind == "P"]
    over_cap = {}
    for g in tb.groups:
        room = int(sum(tb.ts.get((g, s, "50000+"), 0) for s in (1, 2, 3, 4)))
        held = int(
            ((private.industry_group == g) & (private.turnover_k >= 50000)).sum()
        )
        if held > room:
            over_cap[g] = (held, room)
    record = {
        "negative_ons_cells": negative,
        "divisions_over_hmrc_traders": over_traders,
        "groups_over_ons_50m_count": over_cap,
    }
    problems = [k for k, v in record.items() if v]
    if problems:
        raise ValueError(f"The large-firm stratum stops: {record}")
    return record


def uk_firm_large_firm_stratum_input_checks(
    stratum: UKFirmLargeFirmStratum, inputs: UKFirmLargeFirmStratumInputs
) -> dict[str, Any]:
    """Section 7a's input checks on the stratum; a miss raises ``ValueError``.

    Table 12 counts at 250+ exact; private bodies of 1,000+ staff exactly
    BPE's; private jobs by BPE section within 2.5% of Table 5; private
    turnover by section, K left out, within 2.5%; government and non-profit
    turnover within 0.1% of Table 2; and public jobs, with the units under 250
    at Table 12's counts times BPE's government means, within 0.1% of both
    ONS pins.
    """

    tb = _Tables(inputs)
    rows = stratum.rows
    counts = rows.groupby(["industry_group", "ons_legal_status"]).size().to_dict()
    table12_exact = counts == {k: v for k, v in tb.n12.items() if v}
    private = rows[rows.kind == "P"]
    top = int((private.staff >= 1000).sum())
    bpe_top = int(tb.table2("private", "1000+")[0])
    sections: dict[str, Any] = {}
    misses: list[str] = []
    bsec = private.division.map(_bpe_section)
    for s in sorted(set(bsec)):
        cells = [tb.bpe.get(("5", s, w)) for w in ("250-499", "500+")]
        if not all(cells):
            continue
        q = private[bsec == s]
        jobs = float(q.staff.sum()) / sum(c[1] for c in cells)
        entry: dict[str, Any] = {"jobs_ratio": jobs}
        if abs(jobs - 1) > 0.025:
            misses.append(f"private jobs in {s}: {jobs:.4f} of BPE")
        if all(c[2] for c in cells):
            turnover = float(q.turnover_k.sum()) / sum(c[2] for c in cells)
            entry["turnover_ratio"] = turnover
            if abs(turnover - 1) > 0.025:
                misses.append(f"private turnover in {s}: {turnover:.4f} of BPE")
        sections[s] = entry
    totals = {}
    for kind, statuses, key in (
        ("government", (5, 6), "government"),
        ("non_profit", (7,), "nonprofit"),
    ):
        built = float(rows[rows.ons_legal_status.isin(statuses)].turnover_k.sum())
        bpe = sum(tb.table2(key, b)[2] for b in ("250-499", "500-999", "1000+"))
        totals[kind] = built / bpe
        if abs(built / bpe - 1) > 0.001:
            misses.append(f"{kind} turnover: {built / bpe:.5f} of BPE")
    bt = dict(inputs.government_band_means)
    pins = {}
    for s in (5, 6):
        small = sum(
            tb.t12[
                (tb.t12.legal_status == s) & (tb.t12.employment_band == e)
            ].enterprises.sum()
            * bt[e]
            for e in _SMALL_EMPLOYMENT_BANDS
        )
        jobs = float(rows[rows.ons_legal_status == s].staff.sum()) + small
        pin = float(inputs.public_headcount[s])
        pins[str(s)] = jobs / pin
        if abs(jobs / pin - 1) > 0.001:
            misses.append(f"public jobs, status {s}: {jobs / pin:.5f} of ONS")
    if not table12_exact:
        misses.append("Table 12 counts at 250+ are not exact")
    if top != bpe_top:
        misses.append(f"private bodies at 1,000+: {top}, BPE {bpe_top}")
    record = {
        "table12_exact": table12_exact,
        "private_top_band_bodies": top,
        "bpe_private_top_band_bodies": bpe_top,
        "private_by_section": sections,
        "turnover_over_bpe": totals,
        "public_jobs_over_ons": pins,
    }
    if misses:
        raise ValueError(f"The large-firm stratum misses its input checks: {misses}")
    return record


#: The solve's employment target the stratum takes whole: it leaves the solve.
UK_FIRM_LARGE_FIRM_STRATUM_EMPLOYMENT_BAND = EMPLOYMENT_BAND_NAMES[-1]


def uk_firm_large_firm_stratum_target_parts(
    stratum: UKFirmLargeFirmStratum,
    *,
    vat_if_registered_k: np.ndarray,
    threshold_k: float,
    vat_base_k: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """The stratum's part of each solve target, keyed as ``uk_firm_target_values``.

    ``vat_if_registered_k`` is each stratum record's VAT if registered
    (thousands of pounds, from the build's rules); ``vat_base_k`` the VAT base
    the table carries (the rows' own when omitted), which sets the HMRC band.
    Registered traders by band and division, net VAT by band (the bands above
    the threshold the solve fits), the ONS total and the 250+ count.
    """

    rows = stratum.rows
    base = rows.vat_base_k.to_numpy(np.float64) if vat_base_k is None else vat_base_k
    band = uk_firm_large_firm_stratum_hmrc_band_index(base, threshold_k)
    reg = rows.registered.to_numpy(bool)
    vat = np.where(reg, np.asarray(vat_if_registered_k, np.float64), 0.0)
    division = rows.division.to_numpy(np.int64)
    return {
        "hmrc_vat_population": {
            name: float(np.sum(reg & (band == i)))
            for i, name in enumerate(HMRC_BAND_NAMES)
        },
        "ons_firm_population": {"total": float(len(rows))},
        "hmrc_vat_population_sector": {
            str(int(d)): float(np.sum(reg & (division == d))) for d in stratum.traders
        },
        "ons_firm_employment": {
            name: float(len(rows))
            if name == UK_FIRM_LARGE_FIRM_STRATUM_EMPLOYMENT_BAND
            else 0.0
            for name in EMPLOYMENT_BAND_NAMES
        },
        "hmrc_vat_liability": {
            name: float(vat[band == i].sum())
            for i, name in enumerate(HMRC_BAND_NAMES)
            if i >= 2
        },
    }


def uk_firm_large_firm_stratum_leftover_values(
    full: Mapping[str, Mapping[str, float]],
    parts: Mapping[str, Mapping[str, float]],
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """The solve's targets less the stratum's parts, and the full list.

    ``full`` is ``uk_firm_target_values``'s. Every target loses the stratum's
    part (none for a cell the stratum does not reach); the 250+ employment
    target leaves the solve. Returns the leftover values, in ``full``'s order,
    and one row per target (``family``, ``cell``, ``published``,
    ``stratum``, ``leftover``, ``in_solve``). Raises ``ValueError`` when a
    leftover target in the solve is zero or negative.
    """

    families = set(full) | set(parts)
    unknown = sorted(families - set(full))
    if unknown:
        raise ValueError(f"Stratum parts for targets the solve lacks: {unknown}.")
    leftover: dict[str, dict[str, float]] = {}
    rows = []
    for family, cells in full.items():
        part = parts.get(family, {})
        missing = sorted(set(part) - set(cells))
        if missing:
            raise ValueError(
                f"Stratum parts for {family} cells the solve lacks: {missing}."
            )
        out: dict[str, float] = {}
        for cell, value in cells.items():
            stratum = float(part.get(cell, 0.0))
            in_solve = not (
                family == "ons_firm_employment"
                and cell == UK_FIRM_LARGE_FIRM_STRATUM_EMPLOYMENT_BAND
            )
            rows.append(
                {
                    "family": family,
                    "cell": cell,
                    "published": float(value),
                    "stratum": stratum,
                    "leftover": float(value) - stratum,
                    "in_solve": in_solve,
                }
            )
            if in_solve:
                out[cell] = float(value) - stratum
        leftover[family] = out
    table = pd.DataFrame(rows)
    bad = table[table.in_solve & (table.leftover <= 0)]
    if len(bad):
        raise ValueError(
            "Leftover targets are zero or negative: "
            + "; ".join(f"{r.family}/{r.cell} {r.leftover}" for r in bad.itertuples())
        )
    return leftover, table


def uk_firm_large_firm_stratum_rest_ons_turnover(
    ons_turnover: pd.DataFrame, take: pd.DataFrame
) -> pd.DataFrame:
    """ONS's division x turnover band counts less the stratum's (``take``).

    ``ons_turnover`` is the generator's table (``SIC Code``, the band
    columns, ``Total`` and the total row). Each division row loses the bodies
    in its bands, its ``Total`` their sum, and the total row all of them.
    Raises ``ValueError`` if a cell would go negative.
    """

    rest = ons_turnover.copy()
    bands = list(_ONS_TURNOVER_BANDS)
    codes = pd.to_numeric(rest["SIC Code"], errors="coerce")
    is_division = codes.notna()
    divisions = codes[is_division].astype(int)
    taken = take.reindex(index=divisions.to_numpy(), columns=bands, fill_value=0)
    if set(take.index[take.sum(axis=1) > 0]) - set(divisions):
        raise ValueError("The stratum holds bodies in divisions ONS does not list.")
    for band in bands:
        values = rest.loc[is_division, band].to_numpy(np.float64) - taken[
            band
        ].to_numpy(np.float64)
        if np.any(values < 0):
            raise ValueError(
                f"ONS turnover band {band} goes negative without the stratum."
            )
        rest[band] = rest[band].astype(np.float64)
        rest.loc[is_division, band] = values
    total_rows = ~is_division
    removed = taken.to_numpy(np.float64)
    if "Total" in rest.columns:
        rest["Total"] = rest["Total"].astype(np.float64)
        rest.loc[is_division, "Total"] = rest.loc[is_division, "Total"].to_numpy(
            np.float64
        ) - removed.sum(axis=1)
        rest.loc[total_rows, "Total"] = (
            rest.loc[total_rows, "Total"].to_numpy(np.float64) - removed.sum()
        )
    for j, band in enumerate(bands):
        rest.loc[total_rows, band] = (
            rest.loc[total_rows, band].to_numpy(np.float64) - removed[:, j].sum()
        )
    return rest


#: The 250/249 hold's stops (section 6): at most this many weighted jobs
#: moved, and every T4a status x class factor ``g`` of a cell with rows in
#: these bounds.
UK_FIRM_LARGE_FIRM_STRATUM_HOLD_MAX_JOBS = 6_000.0
UK_FIRM_LARGE_FIRM_STRATUM_HOLD_FACTOR_BOUNDS = (0.9, 1.1)
_PUBLIC_STATUSES = (5, 6)
_LARGE_STAFF = 250


def _public_classes(firms: pd.DataFrame) -> np.ndarray:
    # As step T4a classes rows: SIC section O, P or Q, else "other".
    sections = uk_firm_sic_sections(firms["sic_code"])
    return np.where(np.isin(sections, ("O", "P", "Q")), sections, "other")


def hold_uk_firm_large_firm_stratum_public_staff(
    firms: pd.DataFrame,
    stratum_ids: np.ndarray,
    t4a_record: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """The 250/249 hold after the public rescale and T4a (section 6).

    A stratum record of status 5 or 6 is held at 250 staff or more; every
    other status 5 or 6 row at 249 or fewer. Returns a copy of ``firms`` with
    the held ``employment``, step T4a's record with its status and class
    totals and residuals recomputed after the hold (the values before it kept
    under ``before_hold``), and the hold's record: the weighted jobs moved
    and each T4a status x class factor ``g``. Raises ``ValueError`` when the
    hold moves more than ``UK_FIRM_LARGE_FIRM_STRATUM_HOLD_MAX_JOBS`` jobs or
    a factor of a cell with rows lies outside
    ``UK_FIRM_LARGE_FIRM_STRATUM_HOLD_FACTOR_BOUNDS``. Weights and statuses
    do not move.
    """

    e = firms["employment"].to_numpy(np.float64)
    w = firms["firm_weight"].to_numpy(np.float64)
    status = firms["ons_legal_status"].to_numpy().astype(np.int64)
    stratum = np.isin(firms["firm_id"].to_numpy(np.int64), stratum_ids)
    public = np.isin(status, _PUBLIC_STATUSES)
    held = e.copy()
    up = stratum & public
    down = ~stratum & public
    held[up] = np.maximum(e[up], _LARGE_STAFF)
    held[down] = np.minimum(e[down], _LARGE_STAFF - 1)
    moved = math.fsum(w * np.abs(held - e))
    factors = {
        key: float(cell["g"])
        for key, cell in t4a_record["cells"].items()
        if cell.get("rows", 0) > 0
    }
    lo, hi = UK_FIRM_LARGE_FIRM_STRATUM_HOLD_FACTOR_BOUNDS
    outside = {k: g for k, g in factors.items() if not lo <= g <= hi}
    hold = {
        "rule": (
            "after the public rescale and T4a, a stratum body of status 5 or 6 "
            "is held at 250 staff or more and any other status 5 or 6 unit at "
            "249 or fewer"
        ),
        "jobs_moved": moved,
        "jobs_moved_up": math.fsum((w * (held - e))[up]),
        "jobs_moved_down": math.fsum((w * (e - held))[down]),
        "rows_moved_up": int(np.sum(held[up] != e[up])),
        "rows_moved_down": int(np.sum(held[down] != e[down])),
        "max_jobs": UK_FIRM_LARGE_FIRM_STRATUM_HOLD_MAX_JOBS,
        "class_factor": "step T4a's status x class factor g, cells with rows",
        "class_factors": factors,
        "factor_bounds": [lo, hi],
    }
    misses = []
    if moved > UK_FIRM_LARGE_FIRM_STRATUM_HOLD_MAX_JOBS:
        misses.append(
            f"the hold moves {moved:.0f} jobs, more than "
            f"{UK_FIRM_LARGE_FIRM_STRATUM_HOLD_MAX_JOBS:.0f}"
        )
    if outside:
        misses.append(f"class factors outside {lo} to {hi}: {outside}")
    if misses:
        # Report every figure the build would print, so a stop costs no
        # second build to read them.
        raise ValueError(
            "Large-firm stratum hold stops: "
            + "; ".join(misses)
            + f". Jobs moved {hold['jobs_moved']:.0f} (up "
            + f"{hold['jobs_moved_up']:.0f} on {hold['rows_moved_up']} rows, down "
            + f"{hold['jobs_moved_down']:.0f} on {hold['rows_moved_down']} rows); "
            + "class factors: "
            + ", ".join(f"{k} {g:.4f}" for k, g in factors.items())
            + "."
        )
    result = firms.copy()
    result["employment"] = held.astype(firms["employment"].dtype)
    record = dict(t4a_record)
    classes = _public_classes(firms)
    statuses_detail = {}
    for key, entry in t4a_record["statuses_detail"].items():
        rows = public & (status == int(key))
        total = math.fsum((w * held)[rows])
        statuses_detail[key] = {
            **entry,
            "weighted_headcount": total,
            "pin_residual": total - float(entry["target"]),
            "before_hold": {
                "weighted_headcount": entry["weighted_headcount"],
                "pin_residual": entry["pin_residual"],
            },
        }
    per_class = {}
    for key, entry in t4a_record["classes"].items():
        rows = public & (classes == key)
        total = math.fsum((w * held)[rows])
        per_class[key] = {
            **entry,
            "weighted_headcount": total,
            "residual": total - float(entry["target"]),
            "before_hold": {
                "weighted_headcount": entry["weighted_headcount"],
                "residual": entry["residual"],
            },
        }
    record["statuses_detail"] = statuses_detail
    record["classes"] = per_class
    record["large_firm_stratum_hold"] = "status and class totals are after the hold"
    return result, record, hold


#: RB2 (``rb2-seal.md``, section 6): the merged-scheme R&D expenditure
#: credit rate the netting takes out of profit. It is the rule copies'
#: ``RDEC_RATE`` at policyengine-uk ``14babd3d8``
#: (``corporation_tax.rd_relief.expenditure_credit.rate``).
UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE = 0.2


def net_uk_firm_large_firm_stratum_rd_credit(
    firms: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, Any]]:
    """RB2's netting: profit less the R&D credit, floored at zero (section 6).

    With the stratum on and the profit and R&D options both present, right
    after the R&D draw, ``firm_taxable_trading_profit`` becomes
    ``max(T - 0.2 x firm_qualifying_rd_expenditure, 0)`` on every row, in
    double precision from the values as built. ``T`` is the profit step's
    figure, worked back from its allotted HMRC liability. policyengine-uk
    adds the credit to taxable profit, so without this the tax already in
    ``T`` is charged again on the credit. Only claimants have R&D spending,
    so no other row changes. The floor holds because the table has no losses:
    where the credit is above ``T`` the excess stays taxed (a named limit).

    Returns the new profit in row order and the netting record: credit
    netted, profit before and after (weighted), and the rows, weighted
    claimants and credit left taxed where the floor binds.
    """

    profit = firms["firm_taxable_trading_profit"].to_numpy(np.float64)
    rd = firms["firm_qualifying_rd_expenditure"].to_numpy(np.float64)
    w = firms["firm_weight"].to_numpy(np.float64)
    if np.any(rd < 0) or np.any(profit < 0):
        raise ValueError("RB2 netting needs non-negative profit and R&D spending.")
    credit = UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE * rd
    netted = np.maximum(profit - credit, 0.0)
    claim = rd > 0
    binds = credit > profit
    record = {
        "rule": (
            "with the large-firm stratum on, right after the R&D draw, "
            "firm_taxable_trading_profit becomes max(T - 0.2 x "
            "firm_qualifying_rd_expenditure, 0) on every row (RB2, "
            "rb2-seal.md section 6)"
        ),
        "rdec_rate": UK_FIRM_LARGE_FIRM_STRATUM_RDEC_RATE,
        "claimant_rows": int(claim.sum()),
        "claimants_weighted": math.fsum(w[claim]),
        "credit_netted_gbp": math.fsum(w * credit),
        "weighted_profit_before_gbp": math.fsum(w * profit),
        "weighted_profit_after_gbp": math.fsum(w * netted),
        "floor_binds_rows": int(binds.sum()),
        "floor_binds_weighted": math.fsum(w[binds]),
        "credit_left_taxed_gbp": math.fsum((w * (credit - profit))[binds]),
        "profit_bands_note": (
            "uk_firm_profit.bands is the profit step's allotment, from before "
            "this netting"
        ),
    }
    return netted, record


def uk_firm_large_firm_stratum_final_stop(
    firms: pd.DataFrame, stratum: UKFirmLargeFirmStratum, stratum_ids: np.ndarray
) -> dict[str, Any]:
    """The closing stop (section 6): nothing moved a stratum record's place.

    Every stratum record is present once, at weight 1, with its Table 12
    status and 250 staff or more (the ONS 250+ band); a record not of status
    5 or 6 has exactly its stratum staff (only the public rescale, T4a and
    the hold may move public staff). Raises ``ValueError`` otherwise.
    """

    ids = firms["firm_id"].to_numpy(np.int64)
    order = pd.Series(np.arange(len(ids)), index=ids)
    if not order.index.is_unique or not np.all(np.isin(stratum_ids, ids)):
        raise ValueError("Large-firm stratum final stop: stratum records are missing.")
    at = order.loc[np.asarray(stratum_ids, np.int64)].to_numpy()
    weight = firms["firm_weight"].to_numpy(np.float64)[at]
    status = firms["ons_legal_status"].to_numpy().astype(np.int64)[at]
    staff = firms["employment"].to_numpy(np.float64)[at]
    expected_status = stratum.rows["ons_legal_status"].to_numpy(np.int64)
    expected_staff = stratum.rows["staff"].to_numpy(np.float64)
    private = ~np.isin(expected_status, _PUBLIC_STATUSES)
    checks = {
        "weight_one": bool(np.all(weight == 1.0)),
        "status_kept": bool(np.array_equal(status, expected_status)),
        "staff_band_250_plus": bool(np.all(staff >= _LARGE_STAFF)),
        "non_public_staff_kept": bool(
            np.array_equal(staff[private], expected_staff[private])
        ),
        "other_rows_under_250": bool(
            np.all(np.delete(firms["employment"].to_numpy(np.float64), at) < 250)
        ),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Large-firm stratum final stop: {failed} failed.")
    return checks

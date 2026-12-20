"""Made-up published tables for the UK firm large-firm stratum tests.

Every table here is written by the tests: none is read from the repository's
fixtures. The cells are invented at test size, laid out as the repository's
fixture files are, so the re-baseline paper script (which reads those paths
under a repository root) and ``firm_large_firm_stratum`` read the same cells.

The paper script bakes some published figures into its code (HMRC's band
counts, ONS's public sector pins and class levels, BPE's government means and
its Table 2 rows). The made-up tables carry the same figures, so both sides
agree on them; every other cell is made up.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.uk_runtime.firm_large_firm_stratum import (
    UKFirmLargeFirmStratumInputs,
)
from microcosm.build.uk_runtime.firm_sut_ratio import read_uk_firm_sut_source

#: The paper script's literals (published figures it hard-codes).
PAPER_HMRC_BAND_COUNTS = (211400, 683700, 280400, 338600, 186700, 184100, 240500, 45800)
PAPER_HMRC_BAND_VAT_MILLION = (-2910, -300, 2420, 4830, 3970, 6840, 29520, 132800)
PAPER_PUBLIC_HEADCOUNT = {5: 4020e3, 6: 1977e3}
PAPER_PUBLIC_CLASS_TARGETS = {"O": 1665e3, "P": 1658e3, "Q": 2265e3, "other": 409e3}
PAPER_GOVERNMENT_BAND_MEANS = {
    "0-4": 2.0,
    "5-9": 5e3 / 710,
    "10-19": 6e3 / 400,
    "20-49": 28e3 / 870,
    "50-99": 58e3 / 810,
    "100-249": 171e3 / 1045,
}
#: BPE Table 2 at 250+, as the paper script's literals use it.
PAPER_TABLE2 = (
    ("all", "250-499", 5475, 1911, 429862),
    ("all", "500-999", 2890, 2005, 547379),
    ("all", "1000+", 3025, 14120, 2064503),
    ("private", "250-499", 4290, 1491, 407886),
    ("private", "500-999", 2075, 1435, 524307),
    ("private", "1000+", 1970, 8320, 1763807),
    ("government", "250-499", 615, 223, 11100),
    ("government", "500-999", 545, 381, 12871),
    ("government", "1000+", 790, 4948, 251141),
    ("nonprofit", "250-499", 565, 197, 10876),
    ("nonprofit", "500-999", 270, 189, 10200),
    ("nonprofit", "1000+", 265, 852, 49555),
)
VINTAGE = "2024-25"

#: Table 12 groups and the made-up divisions each holds.
GROUP_DIVISIONS: dict[str, tuple[int, ...]] = {
    "01-03": (1, 2),
    "05-39": (6, 10, 20, 35, 37),
    "41-43": (41, 43),
    "45": (45,),
    "46": (46,),
    "47": (47,),
    "49-53": (49, 52),
    "55-56": (55, 56),
    "58-63": (58, 62),
    "64-66": (64, 66),
    "68": (68,),
    "69-75": (70, 71),
    "77-82": (78, 82),
    "84": (84,),
    "85": (85,),
    "86-88": (86, 87),
    "90-99": (90, 94),
}
#: Made-up Table 12 bodies at 250+ by group: statuses 1, 2, 3, 4, 5, 6, 7.
LARGE_BODIES: dict[str, tuple[int, ...]] = {
    "01-03": (60, 2, 3, 5, 4, 0, 0),
    "05-39": (900, 20, 30, 70, 10, 6, 0),
    "41-43": (250, 6, 8, 20, 0, 4, 0),
    "45": (120, 3, 4, 10, 0, 0, 0),
    "46": (420, 10, 12, 30, 0, 0, 0),
    "47": (380, 8, 10, 25, 0, 0, 0),
    "49-53": (300, 8, 9, 25, 12, 10, 0),
    "55-56": (380, 10, 12, 30, 0, 0, 0),
    "58-63": (420, 12, 14, 30, 6, 0, 0),
    "64-66": (330, 8, 10, 30, 8, 0, 0),
    "68": (90, 3, 3, 6, 0, 4, 0),
    "69-75": (520, 25, 15, 40, 20, 0, 30),
    "77-82": (700, 15, 20, 50, 10, 6, 0),
    "84": (20, 0, 0, 4, 300, 150, 0),
    "85": (60, 2, 3, 6, 150, 100, 120),
    "86-88": (280, 10, 12, 30, 250, 30, 250),
    "90-99": (110, 4, 5, 10, 20, 40, 150),
}
#: Made-up ONS bodies above 50 million pounds per group and status.
OVER_50M: dict[str, tuple[int, ...]] = {
    "01-03": (12, 0, 0, 1, 1, 0, 0),
    "05-39": (400, 4, 4, 20, 4, 2, 0),
    "41-43": (90, 1, 1, 4, 0, 1, 0),
    "45": (60, 0, 1, 2, 0, 0, 0),
    "46": (220, 2, 2, 8, 0, 0, 0),
    "47": (150, 1, 2, 6, 0, 0, 0),
    "49-53": (110, 1, 1, 6, 4, 3, 0),
    "55-56": (40, 1, 1, 3, 0, 0, 0),
    "58-63": (160, 2, 2, 8, 2, 0, 0),
    "64-66": (120, 1, 1, 6, 2, 0, 0),
    "68": (30, 0, 0, 1, 0, 1, 0),
    "69-75": (150, 2, 1, 8, 6, 0, 5),
    "77-82": (120, 2, 2, 8, 3, 2, 0),
    "84": (4, 0, 0, 1, 60, 40, 0),
    "85": (8, 0, 0, 1, 30, 20, 30),
    "86-88": (2, 0, 0, 1, 50, 6, 40),
    "90-99": (20, 1, 1, 2, 5, 8, 20),
}
_SMALL_BANDS = ("0-4", "5-9", "10-19", "20-49", "50-99", "100-249")
_STATUS_TURNOVER_BANDS = (
    "0-49",
    "50-99",
    "100-249",
    "250-499",
    "500-999",
    "1000-1999",
    "2000-4999",
    "5000-9999",
    "10000-49999",
    "50000+",
)
#: Made-up BPE Table 5 rows: section -> (businesses, employment thousand,
#: turnover million) at 250-499 and at 500+; turnover None is published x.
TABLE5: dict[str, tuple[tuple[Any, ...], tuple[Any, ...]]] = {
    "A": ((40, 14, 1500), (50, 120, 9000)),
    "BDE": ((60, 21, 9000), (110, 330, 160000)),
    "C": ((500, 175, 60000), (800, 2400, 500000)),
    "F": ((120, 42, 12000), (180, 540, 90000)),
    "G": ((450, 157, 90000), (700, 2800, 800000)),
    "H": ((150, 52, 12000), (230, 900, 140000)),
    "I": ((260, 91, 6000), (300, 1100, 60000)),
    "J": ((220, 77, 40000), (280, 840, 210000)),
    "K": ((140, 49, None), (260, 900, None)),
    "L": ((60, 21, 5000), (70, 160, 15000)),
    "M": ((330, 115, 35000), (480, 1300, 200000)),
    "N": ((450, 157, 25000), (600, 1900, 110000)),
    "P": ((50, 17, 1800), (50, 90, 4000)),
    "Q": ((240, 84, 4500), (220, 700, 30000)),
    "R": ((80, 28, 6000), (90, 260, 25000)),
    "S": ((20, 7, 1200), (25, 60, 5000)),
}
#: Made-up BPE Table 6 rows: division -> the same two bands. "c" is published
#: as disclosive; a count under 25 pools to the section's remainder. Division
#: 84 has no row, as in the published table.
TABLE6: dict[int, tuple[tuple[Any, ...], tuple[Any, ...]]] = {
    1: ((30, 10, 1100), (40, 100, 7000)),
    2: ((5, "c", "c"), (6, "c", "c")),
    6: ((10, 3, 2500), (30, 120, 90000)),
    10: ((260, 90, 30000), (420, 1300, 260000)),
    20: ((180, 63, 22000), (300, 900, 190000)),
    35: ((20, 7, 4000), (40, 120, 50000)),
    37: ((30, 11, 2500), (40, 90, 20000)),
    41: ((70, 24, 7000), (100, 300, 50000)),
    43: ((40, 14, 4000), (70, 210, 35000)),
    45: ((80, 28, 20000), (120, 420, 140000)),
    46: ((200, 70, 50000), (300, 1000, 380000)),
    47: ((170, 59, 20000), (280, 1380, 280000)),
    49: ((100, 35, 8000), (160, 650, 100000)),
    52: ((40, 14, 3500), (60, 230, 35000)),
    55: ((90, 31, 2500), (100, 330, 20000)),
    56: ((170, 60, 3500), (190, 760, 40000)),
    58: ((60, 21, 9000), (80, 240, 60000)),
    62: ((150, 52, 30000), (190, 580, 140000)),
    64: ((90, 31, "x"), (170, 600, "x")),
    66: ((45, 16, "x"), (80, 280, "x")),
    68: ((60, 21, 5000), (70, 160, 15000)),
    70: ((150, 52, 15000), (230, 700, 100000)),
    71: ((140, 49, 15000), (200, 520, 80000)),
    78: ((260, 91, 12000), (360, 1300, 70000)),
    82: ((150, 52, 9000), (200, 520, 35000)),
    85: ((50, 17, 1800), (50, 90, 4000)),
    86: ((120, 42, 2500), (110, 360, 18000)),
    87: ((100, 35, 1800), (90, 300, 10000)),
    90: ((40, 14, 3000), (50, 150, 15000)),
    94: ((15, 5, 900), (20, 50, 4000)),
}
#: Made-up HMRC registered traders by division (before scaling to the bands).
#: Divisions 85, 86, 87 and 94 hold fewer traders than ONS firms above 100,000
#: pounds, so their registration share is below 1.
TRADERS = {
    1: 6000,
    2: 900,
    6: 300,
    10: 4000,
    20: 3000,
    35: 500,
    37: 700,
    41: 9000,
    43: 9000,
    45: 4000,
    46: 9000,
    47: 9000,
    49: 3000,
    52: 1500,
    55: 2500,
    56: 6000,
    58: 1500,
    62: 7000,
    64: 900,
    66: 1500,
    68: 4000,
    70: 6000,
    71: 4000,
    78: 900,
    82: 4000,
    84: 120,
    85: 60,
    86: 90,
    87: 60,
    90: 900,
    94: 110,
}
#: Made-up supply-use input ratios by section: (intermediate, output). S is
#: left out, so its bodies take the rule's default ratio.
SUT = {
    "A": (60, 100),
    "B": (40, 100),
    "C": (65, 100),
    "D": (70, 100),
    "E": (55, 100),
    "F": (60, 100),
    "G": (40, 100),
    "H": (55, 100),
    "I": (50, 100),
    "J": (45, 100),
    "K": (35, 100),
    "L": (25, 100),
    "M": (40, 100),
    "N": (45, 100),
    "O": (40, 100),
    "P": (25, 100),
    "Q": (35, 100),
    "R": (50, 100),
}


def _divisions() -> list[int]:
    return sorted(d for ds in GROUP_DIVISIONS.values() for d in ds)


def _write(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _table12_rows() -> list[list[Any]]:
    rows = []
    for g, large in LARGE_BODIES.items():
        for s in range(1, 8):
            for i, band in enumerate(_SMALL_BANDS):
                if s in (5, 6):
                    count = 40 + 10 * i if g in ("84", "85", "86-88") else 1 + i
                else:
                    count = 1000 // (i + 1)
                rows.append([g, s, band, max(count, 1)])
            rows.append([g, s, "250+", large[s - 1]])
    return rows


def _status_turnover_rows() -> list[list[Any]]:
    rows = []
    for g, large in LARGE_BODIES.items():
        for s in range(1, 8):
            n = large[s - 1]
            for band in _STATUS_TURNOVER_BANDS:
                if band == "50000+":
                    count = OVER_50M[g][s - 1]
                elif band in ("10000-49999", "5000-9999"):
                    count = n + 50
                else:
                    count = 200 + n
                rows.append([g, s, band, count])
    return rows


def _ons_rows(kind: str) -> list[list[Any]]:
    rows = []
    totals = None
    for d in _divisions():
        group = next(g for g, ds in GROUP_DIVISIONS.items() if d in ds)
        share = 1.0 / len(GROUP_DIVISIONS[group])
        if kind == "turnover":
            cells = [4000 + 37 * d, 3000, 2500, 1500, 900, 900 + 3 * d, 900 + 5 * d]
        else:
            large = round(sum(LARGE_BODIES[group]) * share) + (d % 3)
            cells = [9000, 2000, 1200, 800, 400, 250, large]
        rows.append([f"{d:02d}", f"Division {d}", *cells, sum(cells)])
        totals = (
            cells
            if totals is None
            else [a + b for a, b in zip(totals, cells, strict=True)]
        )
    rows.append(["", "Total", *totals, sum(totals)])
    return rows


def write_made_up_stratum_tables(repository: Path) -> dict[str, Path]:
    """Write the made-up tables under ``repository`` in the fixtures' layout.

    Returns the paths: ``fixtures`` (the ``tests/fixtures/uk`` directory the
    paper script reads), ``bpe_large`` (the BPE CSV, outside the fixtures),
    ``processed``, ``attributes`` and ``sut``.
    """

    fixtures = repository / "packages/microcosm-build/tests/fixtures/uk"
    attributes = fixtures / "firm_attributes_2025"
    processed = fixtures / "firm_2024_25"
    sut = fixtures / "firm_sut_industry_2024"
    _write(
        attributes / "ons_legal_status_employment.csv",
        ["industry_group", "legal_status", "employment_band", "enterprises"],
        _table12_rows(),
    )
    _write(
        attributes / "ons_legal_status_turnover.csv",
        ["industry_group", "legal_status", "turnover_band", "enterprises"],
        _status_turnover_rows(),
    )
    turnover_bands = ["0-49", "50-99", "100-249", "250-499", "500-999", "1000-4999"]
    _write(
        processed / "ons_firm_turnover.csv",
        ["SIC Code", "Description", *turnover_bands, "5000+", "Total"],
        _ons_rows("turnover"),
    )
    _write(
        processed / "ons_firm_employment.csv",
        ["SIC Code", "Description", *_SMALL_BANDS, "250+", "Total"],
        _ons_rows("employment"),
    )
    sectors = [[f"{d:05d}", f"Sector {d}", TRADERS[d]] for d in _divisions()]
    _write(
        processed / "hmrc_vat_population_by_sector.csv",
        ["Trade_Sector", "Trade_Sub_Sector", VINTAGE],
        [*sectors, ["Total", "Total", sum(TRADERS.values())]],
    )
    _write(
        processed / "hmrc_vat_liability_by_sector.csv",
        ["Trade_Sector", "Trade_Sub_Sector", VINTAGE],
        [[f"{d:05d}", f"Sector {d}", 10 * d] for d in _divisions()],
    )
    names = [
        "Negative_or_Zero",
        "£1_to_Threshold",
        "£Threshold_to_£150k",
        "£150k_to_£300k",
        "£300k_to_£500k",
        "£500k_to_£1m",
        "£1m_to_£10m",
        "Greater_than_£10m",
    ]
    _write(
        processed / "hmrc_vat_population_by_turnover_band.csv",
        ["Financial_Year", *names, "Unknown", "Total"],
        [[VINTAGE, *PAPER_HMRC_BAND_COUNTS, 1000, sum(PAPER_HMRC_BAND_COUNTS) + 1000]],
    )
    _write(
        processed / "hmrc_vat_liability_by_turnover_band.csv",
        ["Financial_Year", *names, "Unknown", "Total"],
        [[VINTAGE, *PAPER_HMRC_BAND_VAT_MILLION, 0, sum(PAPER_HMRC_BAND_VAT_MILLION)]],
    )
    _write(
        sut / "sut_industry_accounts.csv",
        [
            "industry_code",
            "industry_label",
            "sic_section",
            "imputed_rent",
            "intermediate_consumption",
            "taxes_less_subsidies_on_production",
            "compensation_of_employees",
            "gross_operating_surplus_mixed_income",
            "output_basic_prices",
        ],
        [
            [f"{s}01", f"Industry {s}", s, "false", ic, 1, 20, 100 - ic - 21, y]
            for s, (ic, y) in SUT.items()
        ],
    )
    _write(
        sut / "sut_trade_margins.csv",
        [
            "positive_margin_products",
            "distributors_margins",
            "total_supply_purchasers_prices",
        ],
        [[45, 400, 2000]],
    )
    bpe_rows = [["2", k, w, n, e, v] for k, w, n, e, v in PAPER_TABLE2]
    t5_all = [[0, 0, 0], [0, 0, 0]]
    for section, cells in TABLE5.items():
        for i, (band, (n, e, v)) in enumerate(
            zip(("250-499", "500+"), cells, strict=True)
        ):
            bpe_rows.append(["5", section, band, n, e, "x" if v is None else v])
            t5_all[i][0] += n
            t5_all[i][1] += e
            t5_all[i][2] += v or 0
    bpe_rows[len(PAPER_TABLE2) : len(PAPER_TABLE2)] = [
        ["5", "all", band, *t5_all[i]] for i, band in enumerate(("250-499", "500+"))
    ]
    t6 = []
    for d, cells in TABLE6.items():
        for band, (n, e, v) in zip(("250-499", "500+"), cells, strict=True):
            t6.append(["6", f"{d:02d}", band, n, e, v])
    bpe_rows += [
        ["6", "all", band, *t5_all[i]] for i, band in enumerate(("250-499", "500+"))
    ]
    bpe_rows += t6
    bpe_large = repository / "bpe" / "bpe_large.csv"
    _write(
        bpe_large,
        [
            "table",
            "key",
            "band",
            "businesses",
            "employment_thousand",
            "turnover_million",
        ],
        bpe_rows,
    )
    return {
        "fixtures": fixtures,
        "bpe_large": bpe_large,
        "processed": processed,
        "attributes": attributes,
        "sut": sut,
    }


def made_up_stratum_inputs(paths: dict[str, Path]) -> UKFirmLargeFirmStratumInputs:
    """The stratum inputs read from :func:`write_made_up_stratum_tables`'s files."""

    def read(path: Path) -> pd.DataFrame:
        return pd.read_csv(path, dtype=str)

    return UKFirmLargeFirmStratumInputs(
        table12=read(paths["attributes"] / "ons_legal_status_employment.csv"),
        status_turnover=read(paths["attributes"] / "ons_legal_status_turnover.csv"),
        ons_turnover=read(paths["processed"] / "ons_firm_turnover.csv"),
        ons_employment=read(paths["processed"] / "ons_firm_employment.csv"),
        bpe_large=read(paths["bpe_large"]),
        hmrc_population_sector=read(
            paths["processed"] / "hmrc_vat_population_by_sector.csv"
        ),
        sut_input_ratio=dict(read_uk_firm_sut_source(paths["sut"]).target_input_ratio),
        hmrc_band_counts=tuple(float(v) for v in PAPER_HMRC_BAND_COUNTS),
        public_headcount=dict(PAPER_PUBLIC_HEADCOUNT),
        public_class_targets=dict(PAPER_PUBLIC_CLASS_TARGETS),
        government_band_means=dict(PAPER_GOVERNMENT_BAND_MEANS),
        vintage=VINTAGE,
    )

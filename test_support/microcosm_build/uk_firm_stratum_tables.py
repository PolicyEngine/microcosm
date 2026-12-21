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
    "84": (0, 0, 0, 0, 300, 150, 0),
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
#: Made-up private (statuses 1-4) bodies of 500+ staff in each section,
#: as a share of its bodies of 250+; the rest are 250-499.
_SHARE_500 = 0.485
#: Private staff per body at 250-499: Table 2's (the rule uses Table 2's
#: national mean in that band).
_MEAN_250 = 1491 / 4290 * 1000
#: Made-up section mean staff at 500+, and turnover per head (thousand
#: pounds); K's turnover is published as "x".
_SECTION_500_MEAN = {
    "A": 2200, "BDE": 3400, "C": 3000, "F": 2600, "G": 3800, "H": 3300,
    "I": 3100, "J": 2700, "K": 3200, "L": 2100, "M": 2600, "N": 3000,
    "P": 2000, "Q": 2900, "R": 2500, "S": 2300,
}  # fmt: skip
_SECTION_TURNOVER_PER_HEAD = {
    "A": 110, "BDE": 420, "C": 210, "F": 240, "G": 300, "H": 160, "I": 55,
    "J": 260, "K": None, "L": 210, "M": 150, "N": 65, "P": 50, "Q": 45,
    "R": 85, "S": 60,
}  # fmt: skip
#: Made-up division shares of their section's bodies (the Table 6 rows), with
#: a spread of division means around the section's. Division 2 is published
#: as disclosive ("c") with fewer than 25 bodies, so it pools to its
#: section's remainder; division 84 has no row, as in the published table.
_DIVISIONS_BY_SECTION: dict[str, tuple[tuple[int, float, float], ...]] = {
    "A": ((1, 0.88, 1.02), (2, 0.12, 0.85)),
    "BDE": ((6, 0.4, 1.1), (35, 0.3, 0.95), (37, 0.3, 0.9)),
    "C": ((10, 0.55, 0.9), (20, 0.45, 1.12)),
    "F": ((41, 0.6, 1.05), (43, 0.4, 0.93)),
    "H": ((49, 0.7, 1.04), (52, 0.3, 0.9)),
    "I": ((55, 0.35, 0.92), (56, 0.65, 1.04)),
    "J": ((58, 0.3, 0.9), (62, 0.7, 1.04)),
    "K": ((64, 0.6, 1.08), (66, 0.4, 0.88)),
    "L": ((68, 1.0, 1.0),),
    "M": ((70, 0.55, 1.06), (71, 0.45, 0.93)),
    "N": ((78, 0.6, 1.07), (82, 0.4, 0.9)),
    "P": ((85, 1.0, 1.0),),
    "Q": ((86, 0.55, 1.05), (87, 0.45, 0.94)),
    "R": ((90, 1.0, 1.0),),
    "S": ((94, 1.0, 1.0),),
}
#: Which groups' private bodies make up each section (05-39 and 90-99 are
#: split between two sections; section G is three groups, one division each).
_SECTION_GROUPS: dict[str, tuple[tuple[str, float], ...]] = {
    "A": (("01-03", 1.0),),
    "BDE": (("05-39", 0.3),),
    "C": (("05-39", 0.7),),
    "F": (("41-43", 1.0),),
    "H": (("49-53", 1.0),),
    "I": (("55-56", 1.0),),
    "J": (("58-63", 1.0),),
    "K": (("64-66", 1.0),),
    "L": (("68", 1.0),),
    "M": (("69-75", 1.0),),
    "N": (("77-82", 1.0),),
    "P": (("85", 1.0),),
    "Q": (("86-88", 1.0),),
    "R": (("90-99", 0.7),),
    "S": (("90-99", 0.3),),
}
_G_GROUPS = {45: "45", 46: "46", 47: "47"}
_G_SPREAD = {45: 0.95, 46: 1.0, 47: 1.05}


def _private(group: str) -> int:
    return sum(LARGE_BODIES[group][:4])


def _split(total: int, shares: list[float]) -> list[int]:
    raw = [total * x for x in shares]
    out = [int(x) for x in raw]
    for k in sorted(range(len(raw)), key=lambda k: out[k] - raw[k])[: total - sum(out)]:
        out[k] += 1
    return out


def _cell(n: int, band: str, mean: float, tph: float | None, spread: float):
    staff = _MEAN_250 if band == "250-499" else mean * spread
    jobs = n * staff / 1000
    turnover = None if tph is None else jobs * tph * spread
    return n, jobs, turnover


def made_up_bpe_tables() -> tuple[dict[str, tuple], dict[int, tuple]]:
    """Made-up BPE Table 5 (by section) and Table 6 (by division) rows.

    Each value is ``((businesses, employment thousand, turnover million) at
    250-499, (the same) at 500+)``; turnover ``None`` is published "x". Each
    section holds exactly the made-up Table 12 private bodies of its groups,
    so the stratum's input checks (jobs and turnover by section) hold.
    """

    table6: dict[int, tuple] = {}
    table5: dict[str, tuple] = {}
    sections = dict(_DIVISIONS_BY_SECTION)
    sections["G"] = tuple((d, 0.0, _G_SPREAD[d]) for d in _G_GROUPS)
    for section, divisions in sorted(sections.items()):
        mean = _SECTION_500_MEAN.get(section, 3800)
        tph = _SECTION_TURNOVER_PER_HEAD.get(section, 300)
        if section == "G":
            counts = [_private(_G_GROUPS[d]) for d, _, _ in divisions]
        else:
            total = sum(round(_private(g) * x) for g, x in _SECTION_GROUPS[section])
            counts = _split(total, [x for _, x, _ in divisions])
        cells = []
        for (d, _, spread), n in zip(divisions, counts, strict=True):
            n500 = round(n * _SHARE_500)
            row = tuple(
                _cell(k, band, mean, tph, spread)
                for k, band in ((n - n500, "250-499"), (n500, "500+"))
            )
            cells.append(row)
            table6[d] = row
        table5[section] = tuple(
            (
                sum(c[b][0] for c in cells),
                sum(c[b][1] for c in cells),
                None if tph is None else sum(c[b][2] for c in cells),
            )
            for b in (0, 1)
        )
    return table5, table6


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


def _num(value: Any) -> Any:
    """A made-up number as the CSV carries it (four decimals at most)."""

    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return value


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
                    count = 40 + 10 * i if g in ("84", "85", "86-88") else 0
                else:
                    count = 1000 // (i + 1)
                rows.append([g, s, band, count])
            rows.append([g, s, "250+", large[s - 1]])
    return rows


def _status_turnover_rows() -> list[list[Any]]:
    # Each group x status spreads its Table 12 bodies under 250 staff over the
    # bands below 5 million pounds, so the turnover table agrees with Table 12.
    small: dict[tuple[str, int], int] = {}
    for g, s, band, count in _table12_rows():
        if band != "250+":
            small[g, s] = small.get((g, s), 0) + count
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
                    count = small[g, s] // 7 + n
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
        sectors,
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
        ["Financial_Year", *names, "Total"],
        [[VINTAGE, *PAPER_HMRC_BAND_VAT_MILLION, sum(PAPER_HMRC_BAND_VAT_MILLION)]],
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
    table5, table6 = made_up_bpe_tables()
    bpe_rows = [["2", k, w, n, e, v] for k, w, n, e, v in PAPER_TABLE2]
    t5_all = [[0, 0, 0], [0, 0, 0]]
    for section, cells in table5.items():
        for i, (band, (n, e, v)) in enumerate(
            zip(("250-499", "500+"), cells, strict=True)
        ):
            bpe_rows.append(
                ["5", section, band, n, _num(e), "x" if v is None else _num(v)]
            )
            t5_all[i][0] += n
            t5_all[i][1] += e
            t5_all[i][2] += v or 0
    bpe_rows[len(PAPER_TABLE2) : len(PAPER_TABLE2)] = [
        ["5", "all", band, t5_all[i][0], _num(t5_all[i][1]), _num(t5_all[i][2])]
        for i, band in enumerate(("250-499", "500+"))
    ]
    t6 = []
    for d, cells in sorted(table6.items()):
        for band, (n, e, v) in zip(("250-499", "500+"), cells, strict=True):
            if d == 2:
                e, v = "c", "c"
            elif v is None:
                v = "x"
            t6.append(["6", f"{d:02d}", band, n, _num(e), _num(v)])
    bpe_rows += [
        ["6", "all", band, t5_all[i][0], _num(t5_all[i][1]), _num(t5_all[i][2])]
        for i, band in enumerate(("250-499", "500+"))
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


#: Regions of the made-up region x turnover table (ONS codes).
_REGIONS = (
    "E12000001",
    "E12000002",
    "E12000003",
    "E12000004",
    "E12000005",
    "E12000006",
    "E12000007",
    "E12000008",
    "E12000009",
    "N92000002",
    "S92000003",
    "W92000004",
)
_ONS_TURNOVER_BANDS = (
    "0-49",
    "50-99",
    "100-249",
    "250-499",
    "500-999",
    "1000-4999",
    "5000+",
)
_BPE_BANDS = (
    "1",
    "2 to 4",
    "5 to 9",
    "10 to 19",
    "20 to 49",
    "50 to 99",
    "100 to 199",
    "200 to 249",
    "250 to 499",
    "500 to 999",
    "1000 or more",
)
_BPE_BAND_STAFF = (1, 3, 7, 14, 32, 70, 140, 225, 350, 700, 3000)
#: Central and local government units and employment (thousand) in BPE's
#: bands under 250, set to the paper script's government means.
_GOVERNMENT_SMALL = {
    "5 to 9": (710, 5),
    "10 to 19": (400, 6),
    "20 to 49": (870, 28),
    "50 to 99": (810, 58),
    "100 to 199": (800, 100),
    "200 to 249": (245, 71),
}
#: Published ONS public sector headcounts (thousand), as the paper script
#: and step T4a's tables carry them: Table 1 pins and Table 2 classes.
_PUBLIC_SECTOR_ROWS = (
    ("central_government", 5, "G6NQ", 4020),
    ("local_government", 6, "G6NT", 1977),
)
_PUBLIC_INDUSTRY_ROWS = (
    ("table_2", "construction", "G7ER", 35),
    ("table_2", "hm_forces", "G7EU", 147),
    ("table_2", "police", "G7EX", 283),
    ("table_2", "public_administration", "G7F2", 1235),
    ("table_2", "education", "G7F5", 1658),
    ("table_2", "nhs", "G7FG", 2061),
    ("table_2", "other_health_and_social_work", "G7FJ", 204),
    ("table_2", "other_public_sector", "G7FM", 526),
    ("table_2", "total_public_sector", "G7AU", 6151),
    ("table_1", "central_government", "G6NQ", 4020),
    ("table_1", "local_government", "G6NT", 1977),
    ("table_1", "general_government", "G6NW", 5997),
    ("table_1", "public_corporations", "G7AR", 154),
    ("table_1", "total_public_sector", "G7AU", 6151),
)


def _bpe_size_rows() -> list[list[Any]]:
    rows: list[list[Any]] = []
    for label in (
        "All businesses",
        "All employers",
        "With no employees (unregistered)",
        "With no employees (registered)",
    ):
        rows.append(["Table 1", "private_sector", label, 100000, 400, 300, 100, 9000])
    for band, staff in zip(_BPE_BANDS, _BPE_BAND_STAFF, strict=True):
        n = max(20, 400000 // staff)
        rows.append(
            ["Table 1", "private_sector", band, n, _num(n * staff / 1000)]
            + [_num(n * staff * 0.9 / 1000), _num(n * staff * 0.1 / 1000), n]
        )
    bands = ("Zero or 1 employee", *_BPE_BANDS[1:])
    for sector in (
        "whole_economy",
        "private_sector",
        "central_and_local_government",
        "non_profit",
    ):
        rows.append(["Table 2", sector, "All", 500000, 30000, 27000, 3000, 900000])
        for band, staff in zip(bands, (1, *_BPE_BAND_STAFF[1:]), strict=True):
            n, jobs = max(20, 200000 // staff), None
            if sector == "central_and_local_government" and band in _GOVERNMENT_SMALL:
                n, jobs = _GOVERNMENT_SMALL[band]
            jobs = n * staff / 1000 if jobs is None else jobs
            rows.append(
                ["Table 2", sector, band, n, _num(jobs), _num(jobs * 0.95)]
                + [_num(jobs * 0.05), n]
            )
    return rows


def _bpe_legal_status_rows() -> list[list[Any]]:
    rows: list[list[Any]] = []
    for status in (
        "private_sector",
        "companies",
        "ordinary_partnerships",
        "sole_proprietorships",
    ):
        for label in (
            "All businesses",
            "All employers",
            "With no employees (unregistered)",
            "With no employees (registered)",
        ):
            rows.append([status, label, 100000, "", 400, ""])
        for band, staff in zip(_BPE_BANDS, _BPE_BAND_STAFF, strict=True):
            n = max(20, 300000 // staff)
            rows.append([status, band, n, "", _num(n * staff / 1000), ""])
    return rows


def write_made_up_build_inputs(repository: Path) -> dict[str, Path]:
    """Every directory a build with the large-firm stratum needs, made up.

    :func:`write_made_up_stratum_tables`'s tables plus a region x turnover
    table, BPE size and legal status bands, ASHE section pay, and ONS public
    sector headcounts (the published values the paper script also carries),
    and a corporation tax liability band table. Returns the paths, with
    ``stratum``, ``bpe``, ``paybill``, ``public_sector``,
    ``public_industry`` and ``profit`` added.
    """

    paths = write_made_up_stratum_tables(repository)
    stratum_dir = repository / "firm_bpe_large"
    stratum_dir.mkdir(parents=True, exist_ok=True)
    (stratum_dir / "bpe_large_bands.csv").write_bytes(paths["bpe_large"].read_bytes())
    paths["stratum"] = stratum_dir
    _write(
        paths["attributes"] / "ons_region_turnover.csv",
        ["sic_division", "region_code", "turnover_band", "enterprises"],
        [
            [f"{d:02d}", region, band, 50 + 7 * i + 3 * j + d % 5]
            for d in _divisions()
            for i, region in enumerate(_REGIONS)
            for j, band in enumerate(_ONS_TURNOVER_BANDS)
        ],
    )
    bpe = repository / "firm_bpe"
    _write(
        bpe / "bpe_size_bands.csv",
        [
            "table",
            "sector",
            "size_band",
            "business_number",
            "employment_thousand",
            "employees_thousand",
            "working_proprietors_thousand",
            "turnover_million",
        ],
        _bpe_size_rows(),
    )
    _write(
        bpe / "bpe_legal_status_bands.csv",
        [
            "legal_status",
            "size_band",
            "business_number",
            "business_number_flag",
            "employment_thousand",
            "employment_flag",
        ],
        _bpe_legal_status_rows(),
    )
    paybill = repository / "firm_paybill"
    sections = [chr(c) for c in range(ord("A"), ord("V"))]
    _write(
        paybill / "ashe_section_annual_pay.csv",
        [
            "sic_section",
            "description",
            "jobs_thousand",
            "mean_annual_gross_pay_gbp",
            "marker",
        ],
        [
            [s, f"Section {s}", 100 + 10 * i, 25000 + 1000 * i, ""]
            for i, s in enumerate(sections)
        ]
        + [["ALL", "ALL EMPLOYEES", 3000, 36000, ""]],
    )
    public_sector = repository / "firm_public_sector"
    _write(
        public_sector / "ons_public_sector_employment.csv",
        ["sector", "ons_legal_status", "series_id", "period", "headcount_thousand"],
        [[a, b, c, "Mar 2025", d] for a, b, c, d in _PUBLIC_SECTOR_ROWS],
    )
    public_industry = repository / "firm_public_industry"
    _write(
        public_industry / "ons_public_sector_employment_by_industry.csv",
        ["table", "column", "series_id", "period", "headcount_thousand"],
        [[a, b, c, "Mar 2025", d] for a, b, c, d in _PUBLIC_INDUSTRY_ROWS],
    )
    profit = repository / "firm_profit"
    _write(
        profit / "ct_liability_bands.csv",
        ["band", "lower_gbp", "upper_gbp", "companies", "liability_gbp_million"],
        [
            ["0", 0, 0, 90000, ""],
            [">0-10,000", 0, 10000, 60000, 240],
            [">10,000-1m", 10000, 1000000, 20000, 2000],
            [">1m", 1000000, "", 800, 4000],
            ["POSITIVE", "", "", 80800, 6240],
            ["ALL_RETURNS", "", "", 170800, ""],
        ],
    )
    paths.update(
        bpe=bpe,
        paybill=paybill,
        public_sector=public_sector,
        public_industry=public_industry,
        profit=profit,
    )
    return paths

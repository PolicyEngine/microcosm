"""Tier 2 step T10p-3: seal, build and judge the headcount-to-turnover match
with the count carry reset per industry group and the national preference.

Two opt-in flags are tested together on T5-ph's ``step`` (the reference, never
rebuilt): ``headcount_turnover_pairing`` and ``profit_net_of_rd_credit``. Every
threshold is the pre-registration's (``tier2-T10p3-preregistration.md``, which
keeps T10p's lines); nothing here is fitted, and no seed, strength or draw is
retried. One attempt.

Modes:

- ``--stage0``: no build. Re-derives the reference's headcount consumers from
  its own table (a stop if they differ), then P15 (T10p's rule, both arguments
  off, gives T10p's built headcounts) and P17 (T10p-2's rule, the preference
  off, gives T10p-2's sealed stage 0 headcounts) before any T10p-3 figure, then
  computes the
  matching alone, the repair alone and both, and seals the rows and lines
  expected from the builds. Strength 0.90 is arithmetic for the report only.
- ``--builds``: three thinned builds, one at a time, at the sealed commit, then
  the report.
- ``--p16``: one thinned seed 42 build at the sealed commit with both flags
  off; it must equal T5-ph's ``step`` byte for byte (P16).
- ``--report-only``: the report on existing builds.

Exit codes: 0 done; 2 a stop or a failed condition (not judged).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_attributes import industry_group_divisions
from microcosm.build.uk_runtime.firm_build import (
    UK_FIRM_SECONDARY_THRESHOLD_GBP,
    build_uk_firm_dataset,
)
from microcosm.build.uk_runtime.firm_employment_allowance import (
    uk_firm_employment_allowance_flags,
)
from microcosm.build.uk_runtime.firm_headcount import (
    UK_FIRM_BPE_SIZE_BANDS_FILE,
    uk_firm_employee_size_bands,
    uk_firm_employees,
)
from microcosm.build.uk_runtime.firm_headcount_turnover_pairing import (
    UK_FIRM_PAIRING_STRENGTH,
    UK_FIRM_T10P3_LABELS,
    uk_firm_headcount_turnover_pairing_assignment,
    uk_firm_pairing_edges,
)
from microcosm.build.uk_runtime.firm_pay_by_size import uk_firm_pay_by_size_factors
from microcosm.build.uk_runtime.firm_pay_distribution import (
    assign_uk_firm_pay_below_secondary_threshold,
)
from microcosm.build.uk_runtime.firm_paybill import assign_uk_firm_paybill
from microcosm.build.uk_runtime.firm_profit_net_of_rd_credit import (
    UK_FIRM_PROFIT_NET_LABEL,
    uk_firm_profit_net_of_rd_credit,
)
from microcosm.build.uk_runtime.firm_rateable_value import (
    assign_uk_firm_rateable_value,
    read_uk_firm_rateable_value_source,
)
from microcosm.build.uk_runtime.firm_rd_tax_credits import (
    draw_uk_firm_rd_tax_credits,
    read_uk_firm_rd_source,
)
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_uk_firm_pay_by_size as t5  # noqa: E402
from report_uk_firm_tax_totals_fit import (  # noqa: E402
    ATTRIBUTES,
    PROCESSED,
    REFERENCE_DIRS,
    MixDoubleRules,
    _config,
    peuk_check,
)

BASE_COMMIT = "59a9c4668"
SEEDS = (42, 43, 44)
TOL = 1e-9
STEM = "tier2-T10p3"
PAIRING_FLAG = "headcount_turnover_pairing"
PROFIT_FLAG = "profit_net_of_rd_credit"
PAIRING_KEY = "uk_firm_headcount_turnover_pairing"
PROFIT_KEY = "uk_firm_profit_net_of_rd_credit"
LABELS = (*UK_FIRM_T10P3_LABELS, UK_FIRM_PROFIT_NET_LABEL)
REPORT_ONLY_STRENGTH = 0.90

# --- pins ---------------------------------------------------------------------

#: T5-ph's ``step``: (parquet, receipt). The reference (P1).
REF_PINS = {
    42: (
        "4f0f3f1b38f4efa6229e8f5a0926c560a89920eafe4c994399d48e2e4474b0a9",
        "f9f837f91e006e8a0b32fce8c015952f01fcccff2cfbfe615b9d5f65de3147d9",
    ),
    43: (
        "5d04c0bd48b481a096d76e89e7a9a0441ae6957d3bfaabee0d1fba2c3d36eb75",
        "a7e46665eaf6809024c08b1766208bc9fe8a55abd55f2851879d2a1176fa4c33",
    ),
    44: (
        "1b56b03f066b5b9167910849b026c143d49cff3bac63e458cc7e6a31c9b55fd2",
        "b8b9c1fbc2fc5daa5aac0a9e0d25dce082d11e210d9d832dd0608e330281244a",
    ),
}
#: T5-ph's own ``ref`` (the build before T5): L6 compares with it.
BEFORE_T5_PINS = {
    42: (
        "8addfe468b87240e135519e2546ae15ccf76732ea6cb2f6b8ad8df591ac1f3b8",
        "afbde05d052dbf41cc5b543c3fe831fdc6e46b696e661d8c814d44d6c8fde8ac",
    ),
    43: (
        "4c5a1fee254c9b89b5d37c0d1b36f7859b85b07683879ea0c1647a9379b1848e",
        "9ac374c8dcb54777db1729a6b982a0f2235f6c38e3a69e9da549d885d0b1d85b",
    ),
    44: (
        "0d324ef69a0b5cab5e2901558d6213e4d47b60816805c41ad30f534c0b116658",
        "63bfa95bfc1de4657555e3ee924b00f69e51664c8e0d2e01e1d539fd24cb38f6",
    ),
}
#: T10p's built tables (``tier2-T10p-provenance.json``): P15.
T10P_PINS = {
    42: "ed61daff105f5ccfff9188e015f8380228e1047767d7d5231c5f9798f84ae516",
    43: "e71d7f44dd7f60b4d6ce028654b73e4008b15f445936b56590dad9f72ff91992",
    44: "bce390931f622126a2f5233e3d2059a18495c622e427d1b598151417c1139374",
}
#: T10p-2's sealed stage 0 rows (``tier2-T10p2-seal-record.md``): P17.
T10P2_STAGE0_PINS = {
    42: "b38d7074ac0a592b86049279e76287f824ca167c5c544a353e329156195a1eec",
    43: "a9156a1d12a3fe019342436bd859e32ba075d0b9ef1e31aaaff8728018bfbfa2",
    44: "31b936fc8567a8ee2d0ed626015c32398766cb89b30e86df42c7ca78d787d36a",
}
T5PH_RESULTS_SHA256 = "5e73f26180135672837863a5902809da8022a5dbf9e0048533f7012225fbd796"
BPE_SIZE_BANDS_SHA256 = (
    "b636affd3b889f987f2787fbd9f44c79def85584550b4a205f0a4bd1bfa67275"
)
OFFICIALS = {
    "corporation_tax": ("corporation_tax", "hmrc_liabilities_fy", 87_945_000_000.0),
    "nndr3_gross": ("firm_business_rates", "nndr3_gross_rates_payable", None),
    "claimants": ("employment_allowance_claimants", "hmrc_claimants", 1_223_000.0),
}

# --- lines (section 6) and ranges (section 7) ---------------------------------

L1_RANGE = (0.54, 1.86)
L1_BANDS = {
    "10-19": (10, 19, ("10 to 19",)),
    "20-49": (20, 49, ("20 to 49",)),
    "50-99": (50, 99, ("50 to 99",)),
    "100-249": (100, 249, ("100 to 199", "200 to 249")),
}
L2_FLOOR = 0.9980
L3_ROW_WEIGHTS = 2.0
L4_LIMIT = 167.0
L5_RANGE = (0.97, 1.03)
L7_RANGE = (0.85, 1.25)
L8_RANGE = (0.98, 1.02)
L9_RANGE = (0.98, 1.02)
ONS_EDGES = np.array([4, 9, 19, 49, 99, 249])
ONS_LABELS = ("0-4", "5-9", "10-19", "20-49", "50-99", "100-249", "250+")
RANGES: dict[str, tuple[float, float]] = {
    "bad share, all with staff": (0.11, 0.13),
    "bad share, 250-999": (0.10, 0.20),
    "paybill above turnover (£)": (45e9, 65e9),
    "large claimants' R&D (£)": (28e9, 31e9),
    "CT before the credit / HMRC": (1.003, 1.008),
    "CT after the credit / HMRC": (0.94, 0.96),
    "profit, change (£)": (-10e9, -6e9),
    "R&D credit (£)": (8.5e9, 10.5e9),
    "R&D credit paid out in cash (£)": (3.5e9, 6e9),
    "private staff, change": (-0.01, 0.01),
    "private staff at 1000+, change": (-0.15, 0.15),
    "division bands emptied": (150, 400),
    "NIC after the allowance, change (£)": (-2e9, 0.5e9),
    "levy, change (£)": (-0.08e9, 0.03e9),
    "allowance cost, change (£)": (-0.05e9, 0.05e9),
}
#: T10p-3's report-only rows (section 7, Fable's E12), per seed.
T10P3_RANGES: dict[str, tuple[float, float]] = {
    "both-allowed share": (0.5, 1.0),
    "national choice differs, share": (0.10, 0.40),
    "national move, 100-249 band (firms)": (-70.0, 70.0),
    "L3 worst cell (row weights)": (0.5, 1.3),
    "F per seed": (150, 300),
}
#: Below this both-allowed share on any seed, a pass is labelled (E13).
IDLE_SHARE = 0.05
IDLE_LABEL = "passed with the national preference mostly idle"
#: Read on the three-seed mean only.
MEAN_RANGES = {"bad share, 1000+": (0.65, 0.85)}
#: Stage 0 only, for the matching without the repair.
UNREPAIRED_RANGES = {
    "CT before the credit / HMRC": (1.02, 1.035),
    "CT after the credit / HMRC": (0.945, 0.965),
}

# --- columns (section 5) ------------------------------------------------------

EMPLOYMENT = "ons_employment"
EMPLOYEES = "firm_employees"
BAND = "firm_employee_size_band"
PAYBILL = "firm_paybill"
MEAN_PAY = "firm_mean_pay"
BELOW_COUNT = "firm_employees_below_secondary_threshold"
BELOW_PAY = "firm_paybill_below_secondary_threshold"
RULE_CLAIMS = "firm_employment_allowance_rule_claims"
SD_FLAG = "firm_is_single_director_company"
CLAIMS = "firm_claims_employment_allowance"
RD = "firm_qualifying_rd_expenditure"
SME = "firm_is_sme"
RV = "firm_rateable_value"
PROFIT = "firm_taxable_trading_profit"
TURNOVER = "firm_turnover"
P_COLUMNS = (EMPLOYMENT, EMPLOYEES, BAND, SD_FLAG, RULE_CLAIMS, BELOW_COUNT, RD, SME)
P7_COLUMNS = (PAYBILL, MEAN_PAY, BELOW_PAY, CLAIMS)
LISTED_COLUMNS = (*P_COLUMNS, *P7_COLUMNS, RV, PROFIT)
CHAIN_COLUMNS = tuple(c for c in LISTED_COLUMNS if c not in (EMPLOYMENT, PROFIT))

#: Receipt keys that may differ (section 5). The last three only sum listed
#: columns; they are named here for the pre-build review.
RECEIPT_MAY_DIFFER = {
    "output",
    "config",
    "uk_firm_headcount",
    "uk_firm_pay_by_size",
    "uk_firm_pay_distribution",
    "uk_firm_employment_allowance",
    "uk_firm_employment_allowance_takeup",
    "uk_firm_rd_tax_credits",
    "uk_firm_rateable_value",
    "uk_firm_profit",
    PAIRING_KEY,
    PROFIT_KEY,
    "uk_firm_paybill_fallback_counts",
    "uk_firm_paybill_in_frame",
    "uk_firm_paybill_anchor",
}
OUTPUT_MAY_DIFFER = {"sha256", "weighted_paybill_gbp"}
HEADCOUNT_MAY_DIFFER = {
    "paybill_vs_bpe_employees_x_ashe_mean",
    "weighted_employees",
    "weighted_ons_employment",
    "bpe_reconciliation",
}

SRC = "packages/microcosm-build/src/microcosm/build/uk_runtime"
TESTS = "packages/microcosm-build/tests/engine_free/uk"
CHANGELOG = "changelog.d/1705-uk-firm-headcount-turnover-pairing.added.md"
CHANGELOG_T10P2 = "changelog.d/2091-uk-firm-headcount-pairing-group-reset.changed.md"
CHANGELOG_T10P3 = (
    "changelog.d/2091-uk-firm-headcount-pairing-national-preference.changed.md"
)
PLAN = "docs/firm-support-plan.md"
INSERT_ONLY = (f"{SRC}/firm_build.py", "tools/build_uk_firms.py", PLAN)
NEW_FILES = (
    f"{SRC}/firm_headcount_turnover_pairing.py",
    f"{SRC}/firm_profit_net_of_rd_credit.py",
    f"{TESTS}/test_uk_firm_headcount_turnover_pairing.py",
    f"{TESTS}/test_uk_firm_profit_net_of_rd_credit.py",
    "tools/report_uk_firm_headcount_turnover_pairing.py",
    CHANGELOG,
    CHANGELOG_T10P2,
    CHANGELOG_T10P3,
)

_w = t5._w
_status = t5._status
_close = t5._close
_jsonable = t5._jsonable


class StopError(Exception):
    """A pre-registered stop: the step is not run, or not judged."""


def _total(table: pd.DataFrame, values: np.ndarray) -> float:
    return math.fsum(_w(table) * np.asarray(values, dtype=np.float64))


def private(table: pd.DataFrame) -> np.ndarray:
    """P: in-frame rows of legal statuses 1-4."""

    return (_status(table) <= 4) & table["in_frame"].to_numpy(bool)


# --- sources and pins ---------------------------------------------------------


def industry_groups() -> list[str]:
    """ONS Table 12's industry group keys, as the build reads them."""

    table = pd.read_csv(Path(ATTRIBUTES) / "ons_legal_status_employment.csv", dtype=str)
    return list(dict.fromkeys(table["industry_group"].str.strip()))


def read_bpe_table_1() -> pd.DataFrame:
    path = Path(REFERENCE_DIRS["bpe_dir"]) / UK_FIRM_BPE_SIZE_BANDS_FILE
    if sha256_file(path) != BPE_SIZE_BANDS_SHA256:
        raise StopError(f"{path.name} differs from its pin.")
    table = pd.read_csv(path)
    keep = (table["table"] == "Table 1") & (table["sector"] == "private_sector")
    return table[keep].set_index("size_band")


def read_sources() -> dict[str, Any]:
    ashe = pd.read_csv(
        Path(REFERENCE_DIRS["paybill_dir"]) / "ashe_section_annual_pay.csv", dtype=str
    )
    row = ashe[ashe["sic_section"].str.strip() == "ALL"].iloc[0]
    return {
        **t5.read_sources(t5.PAY_BY_SIZE_DIR, True),
        "rd": read_uk_firm_rd_source(REFERENCE_DIRS["rd_tax_credits_dir"]),
        "rv": read_uk_firm_rateable_value_source(REFERENCE_DIRS["rateable_value_dir"]),
        "bpe table 1": read_bpe_table_1(),
        "industry groups": industry_groups(),
        "ASHE pay": float(row["jobs_thousand"])
        * 1_000.0
        * float(row["mean_annual_gross_pay_gbp"]),
    }


def load_pinned(
    folder: Path, pins: tuple[str, str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    parquet = folder / "uk_firms.parquet"
    receipt = folder / "uk_firms.receipt.json"
    if (sha256_file(parquet), sha256_file(receipt)) != pins:
        raise StopError(f"{folder} differs from its pins.")
    return pd.read_parquet(parquet), json.loads(receipt.read_text())


def load_t5ph_taxes(path: Path) -> dict[str, Any]:
    if sha256_file(path) != T5PH_RESULTS_SHA256:
        raise StopError(f"{path.name} differs from its pin.")
    return json.loads(path.read_text())["taxes"]


def officials(tax: dict[str, Any]) -> dict[str, float]:
    out = {}
    for name, (total, basis, pinned) in OFFICIALS.items():
        value = next(
            float(entry["official"])
            for entry in tax["against_official"][total]
            if entry["basis"] == basis
        )
        if pinned is not None and value != pinned:
            raise StopError(f"official {name} is {value}, not {pinned}.")
        out[name] = value
    return out


def code_state() -> dict[str, Any]:
    """The branch changes only the files section 5 names; three of them by
    insertion only; no fixture changes (P10)."""

    changed = t5.git("diff", "--name-only", BASE_COMMIT).split()
    changed += t5.git("ls-files", "--others", "--exclude-standard").split()
    removed = {
        path: int(t5.git("diff", "--numstat", BASE_COMMIT, "--", path).split()[1])
        for path in INSERT_ONLY
        if path in changed
    }
    outside = sorted(set(changed) - {*INSERT_ONLY, *NEW_FILES})
    return {
        "holds": not outside and not any(removed.values()),
        "changed": sorted(changed),
        "outside section 5": outside,
        "lines removed": removed,
    }


# --- the build's consumers of headcount, on an exported table -----------------


def chain(
    table: pd.DataFrame,
    sources: dict[str, Any],
    seed: int,
    employment: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Everything the build computes from headcount, in the build's order, on an
    exported table: employees and size band, paybill, T5's pay by size, mean
    pay, the below-threshold pair, the allowance flags, R&D, rateable value and
    take-up."""

    t = table.copy()
    if employment is not None:
        t[EMPLOYMENT] = np.asarray(employment).astype(t[EMPLOYMENT].dtype)
    status, now = _status(t), t[EMPLOYMENT].to_numpy()
    employees = np.asarray(uk_firm_employees(status, now)).astype(t[EMPLOYEES].dtype)
    t[EMPLOYEES] = employees
    t[BAND] = pd.Series(
        np.asarray(uk_firm_employee_size_bands(employees)).astype(str), index=t.index
    ).astype(t[BAND].dtype)
    before = np.asarray(assign_uk_firm_paybill(t, sources["paybill"]), dtype=np.float64)
    t[PAYBILL] = before
    factor, t5_record = uk_firm_pay_by_size_factors(
        t, t, sources["paybill"], sources["pay_by_size"]
    )
    t[PAYBILL] = np.where(factor == 1.0, before, before * factor)
    t[MEAN_PAY] = t5._mean_pay(t[PAYBILL].to_numpy(np.float64), employees)
    below = assign_uk_firm_pay_below_secondary_threshold(
        t, sources["pay_distribution"], threshold_gbp=UK_FIRM_SECONDARY_THRESHOLD_GBP
    )
    t[BELOW_COUNT] = below[BELOW_COUNT].astype(t[BELOW_COUNT].dtype)
    t[BELOW_PAY] = below[BELOW_PAY]
    flags = uk_firm_employment_allowance_flags(status, now)
    t[RULE_CLAIMS], t[SD_FLAG] = flags[CLAIMS], flags[SD_FLAG]
    rd = draw_uk_firm_rd_tax_credits(t, sources["rd"], seed=int(seed))
    t[RD], t[SME] = rd.qualifying_rd_expenditure, rd.is_sme
    t[RV] = assign_uk_firm_rateable_value(t, sources["rv"])
    t[CLAIMS], take = t5.takeup_draw(t, sources, int(seed))
    return t, {
        "uk_firm_pay_by_size": t5_record,
        "uk_firm_employment_allowance_takeup": take,
        "uk_firm_rd_tax_credits": dict(rd.diagnostics),
    }


def compare_columns(
    mine: pd.DataFrame, theirs: pd.DataFrame, columns: tuple[str, ...]
) -> dict[str, int]:
    """Rows that differ per column: floats beyond 1e-9 relative, the rest
    exactly. Only columns with a difference are returned."""

    out = {}
    for column in columns:
        a, b = mine[column], theirs[column]
        if a.dtype != b.dtype:
            out[column] = len(b)
            continue
        if pd.api.types.is_float_dtype(b):
            x, y = a.to_numpy(np.float64), b.to_numpy(np.float64)
            differ = np.abs(x - y) > TOL * np.maximum(np.abs(x), np.abs(y))
            differ |= np.isnan(x) != np.isnan(y)
        else:
            differ = a.astype(str).to_numpy() != b.astype(str).to_numpy()
        if differ.any():
            out[column] = int(differ.sum())
    return out


def match(
    table: pd.DataFrame, sources: dict[str, Any], seed: int, strength: float
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """The matching alone, through the chain."""

    employment, record = uk_firm_headcount_turnover_pairing_assignment(
        table,
        industry_groups=sources["industry groups"],
        seed=seed,
        strength=strength,
        employment_column=EMPLOYMENT,
        division_column="firm_sic_division",
    )
    out, records = chain(table, sources, seed, employment)
    return out, record, records


def repair(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    net, record = uk_firm_profit_net_of_rd_credit(table)
    return table.assign(**{PROFIT: net}), record


# --- the lines (section 6) ----------------------------------------------------


def _range(name: str, ref: float | None, value: float, limits) -> dict[str, Any]:
    low, high = limits
    return {
        "line": name,
        "ref": ref,
        "step": value,
        "limits": [low, high],
        "passes": bool(low <= value <= high),
    }


def turnover_per_employee(
    table: pd.DataFrame, bpe: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """L1's measure: private turnover without finance over private employees with
    finance, against BPE 2025 Table 1 on the same basis."""

    mine, w = private(table), _w(table)
    staff = table[EMPLOYEES].to_numpy(np.float64)
    turnover = np.where(
        table["firm_sic_section"].astype(str).to_numpy() == "K",
        0.0,
        table[TURNOVER].to_numpy(np.float64),
    )
    out = {}
    bands = {
        "1": (1, 1, ("1",)),
        "2-4": (2, 4, ("2 to 4",)),
        "5-9": (5, 9, ("5 to 9",)),
        **L1_BANDS,
        "250-499": (250, 499, ("250 to 499",)),
        "500-999": (500, 999, ("500 to 999",)),
        "1000+": (1_000, math.inf, ("1000 or more",)),
        "250+": (250, math.inf, ("250 to 499", "500 to 999", "1000 or more")),
    }
    for name, (low, high, rows) in bands.items():
        m = mine & (staff >= low) & (staff <= high)
        model = math.fsum((w * turnover)[m]) / math.fsum((w * staff)[m])
        official = float(bpe.loc[list(rows), "turnover_million"].sum()) * 1e6
        official /= float(bpe.loc[list(rows), "employees_thousand"].sum()) * 1e3
        model_total = math.fsum((w * turnover)[m])
        official_total = float(bpe.loc[list(rows), "turnover_million"].sum()) * 1e6
        out[name] = {
            "model": model,
            "bpe": official,
            "ratio": model / official,
            "turnover / BPE": model_total / official_total,
        }
    return out


def ons_band(table: pd.DataFrame) -> np.ndarray:
    return np.searchsorted(ONS_EDGES, table[EMPLOYMENT].to_numpy(), side="left")


def ons_band_accuracy(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, Any]:
    """L2: mean over the seven bands of 1 - |step / ref - 1|, private firms."""

    a, b = (
        np.bincount(ons_band(t)[private(t)], _w(t)[private(t)], len(ONS_LABELS))
        for t in (ref, step)
    )
    accuracy = 1.0 - np.abs(b / a - 1.0)
    return {
        "mean accuracy": float(accuracy.mean()),
        "by band": {
            label: {"ref": float(x), "step": float(y), "accuracy": float(z)}
            for label, x, y, z in zip(ONS_LABELS, a, b, accuracy, strict=True)
        },
    }


def table_12_cells(
    ref: pd.DataFrame, step: pd.DataFrame, groups: list[str]
) -> dict[str, Any]:
    """L3: the change in each status x ONS band x Table 12 group cell, over the
    largest row weight of that status in that group on ``ref``. T3's own
    yardstick, the cell's largest row weight, is beside it and not judged."""

    mine = private(ref)
    group_of = industry_group_divisions(groups)
    keys = pd.DataFrame(
        {
            "status": _status(ref),
            "group": ref["firm_sic_division"].astype(int).map(group_of),
            "before": ons_band(ref),
            "after": ons_band(step),
            "w": _w(ref),
        }
    )[mine]
    if keys["group"].isna().any():
        raise StopError("a private firm's division has no Table 12 group.")
    by = ["status", "group"]
    a = keys.groupby([*by, "before"])["w"].agg(["sum", "max"])
    b = keys.groupby([*by, "after"])["w"].sum()
    a.index.names = b.index.names = [*by, "band"]
    cells = pd.concat([a, b.rename("after")], axis=1).fillna(0.0)
    cells["miss"] = cells["after"] - cells["sum"]
    largest = keys.groupby(by)["w"].max()
    cells = cells.join(largest.rename("yardstick"), on=by)
    cells["ratio"] = cells["miss"].abs() / cells["yardstick"]
    own = cells["miss"].abs() / cells["max"].where(cells["max"] > 0)
    worst = cells["ratio"].idxmax()
    return {
        "cells": int(len(cells)),
        "worst ratio": float(cells["ratio"].max()),
        "worst cell": {
            "status": int(worst[0]),
            "group": str(worst[1]),
            "band": ONS_LABELS[int(worst[2])],
            "miss (firms)": float(cells.loc[worst, "miss"]),
        },
        "largest miss (firms)": float(cells["miss"].abs().max()),
        "T3's yardstick (not judged): worst ratio": float(own.max()),
        "T3's yardstick (not judged): cells above 2": int((own > 2).sum()),
        "misses (firms)": {
            f"{s}|{g}|{ONS_LABELS[int(e)]}": float(v)
            for (s, g, e), v in cells["miss"].items()
        },
    }


def group_carry_check(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    record: dict[str, Any],
    groups: list[str],
    cells: dict[str, Any],
) -> dict[str, Any]:
    """P6: M at the end of each group, for every status and rule edge, worked
    out again from ``ref`` and ``step`` without the module, against the
    receipt (1e-9 relative to the status's weight in the group); and each L3
    cell's miss against M at its upper ONS edge less M at its lower one."""

    group_of = industry_group_divisions(groups)
    mine, w = private(ref), _w(ref)
    status = _status(ref)
    group = ref["firm_sic_division"].astype(int).map(group_of).to_numpy()
    old, new = ref[EMPLOYMENT].to_numpy(), step[EMPLOYMENT].to_numpy()
    carry = record["group_carry"]
    national = record.get("national_carry")
    worst, worst_l3, worst_n, missing = 0.0, 0.0, 0.0, []
    seen = set()
    for code in (1, 2, 3, 4):
        ends: dict[int, list[float]] = {}
        for g in dict.fromkeys(group[mine & (status == code)]):
            m = mine & (status == code) & (group == g)
            scale = max(math.fsum(w[m]), 1.0)
            got = carry.get(str(code), {}).get(str(g))
            if got is None:
                missing.append(f"{code}|{g}")
                continue
            seen.add(f"{code}|{g}")
            at = {}
            for edge in uk_firm_pairing_edges(code):
                mine_m = math.fsum(w[m & (new <= edge)]) - math.fsum(
                    w[m & (old <= edge)]
                )
                at[int(edge)] = mine_m
                ends.setdefault(int(edge), []).append(mine_m)
                theirs = got["edges"][str(int(edge))]["miss"]
                worst = max(worst, abs(mine_m - theirs) / scale)
            lows = (None, *ONS_EDGES.tolist())
            highs = (*ONS_EDGES.tolist(), None)
            for k, (low, high) in enumerate(zip(lows, highs, strict=True)):
                band = (at[high] if high is not None else 0.0) - (
                    at[low] if low is not None else 0.0
                )
                l3 = cells["misses (firms)"].get(f"{code}|{g}|{ONS_LABELS[k]}", 0.0)
                worst_l3 = max(worst_l3, abs(band - l3) / scale)
        if national is not None and ends:
            # T10p-3: N at the end equals the sum of the recomputed group ends,
            # within 1e-9 times the status's weight in P (Fable's E11).
            scale = max(math.fsum(w[mine & (status == code)]), 1.0)
            for edge, values in ends.items():
                got_n = national.get(str(code), {}).get(str(edge))
                if got_n is None:
                    missing.append(f"{code}|N|{edge}")
                    continue
                gap = abs(got_n["national_miss"] - math.fsum(values)) / scale
                worst_n = max(worst_n, gap)
    extra = sorted(f"{code}|{g}" for code, gs in carry.items() for g in gs)
    extra = [key for key in extra if key not in seen]
    return {
        "holds": not missing
        and not extra
        and worst <= TOL
        and worst_l3 <= TOL
        and worst_n <= TOL,
        "largest gap, M (relative)": worst,
        "largest gap, N against the sum of group ends (relative to P)": worst_n,
        "largest gap, L3 cell against M (relative)": worst_l3,
        "groups missing from the receipt": missing,
        "groups only in the receipt": extra,
    }


def forced_beside_l3(cells: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Printed only: F at each L3 cell's two ONS edges and B2's bound. The limit
    is 2 row weights whatever F is."""

    out = {}
    for key, miss in cells["misses (firms)"].items():
        code, g, band = key.split("|")
        entry = record["group_carry"][code][g]
        k = ONS_LABELS.index(band)
        low = None if k == 0 else int(ONS_EDGES[k - 1])
        high = None if k == len(ONS_EDGES) else int(ONS_EDGES[k])
        f = sum(entry["edges"][str(e)]["forced"] for e in (low, high) if e is not None)
        f_wide = sum(
            entry["edges"][str(e)]["forced_beyond_tolerance"]
            for e in (low, high)
            if e is not None
        )
        half = 0.5 * sum(e is not None for e in (low, high))
        w = entry["largest_row_weight"]
        out[key] = {
            "miss in row weights": abs(miss) / w,
            "F at its two edges": int(f),
            "B2 bound in row weights": half + f,
            "F above definition 5's tolerance": int(f_wide),
            "B2 bound with that F": half + f_wide,
        }
    worst = max(out, key=lambda k: out[k]["miss in row weights"])
    return {
        "worst cell": {"cell": worst, **out[worst]},
        "cells with a forced edge": int(
            sum(v["F at its two edges"] > 0 for v in out.values())
        ),
        "cells above 2 row weights": {
            k: v for k, v in out.items() if v["miss in row weights"] > L3_ROW_WEIGHTS
        },
        "largest |M| / W in any group": max(
            g["largest_abs_miss_over_w"]
            for gs in record["group_carry"].values()
            for g in gs.values()
        ),
        "forced moves above definition 5's tolerance": int(
            sum(
                v["forced_beyond_tolerance"]
                for gs in record["group_carry"].values()
                for g in gs.values()
                for v in g["edges"].values()
            )
        ),
        "forced moves, all statuses, groups and edges": int(
            sum(
                v["forced"]
                for gs in record["group_carry"].values()
                for g in gs.values()
                for v in g["edges"].values()
            )
        ),
    }


def judge(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    before_t5: pd.DataFrame,
    tax: dict[str, dict[str, Any]],
    take: dict[str, dict[str, Any]],
    sources: dict[str, Any],
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """L1-L9 for one seed. ``tax`` and ``take`` have ``ref``, ``step`` and
    ``before T5``. ``record`` is the pairing record, for the printed F."""

    bpe = sources["bpe table 1"]
    off = officials(tax["ref"])
    lines: list[dict[str, Any]] = []
    a, b = turnover_per_employee(ref, bpe), turnover_per_employee(step, bpe)
    for band in L1_BANDS:
        name = f"L1 turnover per employee / BPE, {band}"
        lines.append(_range(name, a[band]["ratio"], b[band]["ratio"], L1_RANGE))
    bands = ons_band_accuracy(ref, step)
    lines.append(
        _range(
            "L2 ONS employment bands, mean accuracy against ref",
            1.0,
            bands["mean accuracy"],
            (L2_FLOOR, 1.0),
        )
    )
    cells = table_12_cells(ref, step, sources["industry groups"])
    lines.append(
        _range(
            "L3 Table 12 cells, worst miss in row weights",
            0.0,
            cells["worst ratio"],
            (0.0, L3_ROW_WEIGHTS),
        )
    )
    large = [
        math.fsum(_w(t)[private(t) & (t[EMPLOYMENT].to_numpy() >= 250)])
        for t in (ref, step)
    ]
    lines.append(
        _range(
            "L4 private firms at 250+, change",
            0.0,
            large[1] - large[0],
            (-L4_LIMIT, L4_LIMIT),
        )
    )

    def each(read, limits, name):
        lines.append(_range(name, read(tax["ref"]), read(tax["step"]), limits))

    each(
        lambda x: x["components"]["rates"]["gross"] / off["nndr3_gross"],
        L5_RANGE,
        "L5 gross rates / NNDR3",
    )
    cuts = {
        name: t5.cut_ratios(t, sources["pay_by_size"], "A")
        for name, t in (("before T5", before_t5), ("ref", ref), ("step", step))
    }
    t5_lines = {
        name: t5.t_lines(
            cuts["before T5"],
            cuts[name],
            tax["before T5"],
            tax[name],
            take["before T5"],
            take[name],
        )
        for name in ("ref", "step")
    }
    for name, entry in t5_lines["step"].items():
        if name != "passes":
            lines.append(
                {
                    "line": f"L6 {name}",
                    "before T5": entry["ref"],
                    "ref": t5_lines["ref"][name]["step"],
                    "step": entry["step"],
                    "limits": "T5's own rule, against the build before T5",
                    "passes": bool(entry["passes"]),
                }
            )
    lines.append(
        _range(
            "L7 paybill / ASHE",
            _total(ref, ref[PAYBILL]) / sources["ASHE pay"],
            _total(step, step[PAYBILL]) / sources["ASHE pay"],
            L7_RANGE,
        )
    )
    each(
        lambda x: x["components"]["ea"]["claimants"] / off["claimants"],
        L8_RANGE,
        "L8 Employment Allowance claimants / HMRC",
    )
    each(
        lambda x: x["components"]["ct"]["ct_before_credits"] / off["corporation_tax"],
        L9_RANGE,
        "L9 corporation tax before the R&D credit / HMRC",
    )
    return {
        "lines": lines,
        "passes": all(line["passes"] for line in lines),
        "turnover per employee": {"ref": a, "step": b},
        "ONS bands": bands,
        "Table 12 cells": cells,
        "L3 beside: F and B2 (printed only)": (
            forced_beside_l3(cells, record) if record is not None else None
        ),
        "P6 group carry": (
            group_carry_check(ref, step, record, sources["industry groups"], cells)
            if record is not None
            else None
        ),
    }


# --- figures that are reported, not judged (section 7) ------------------------


def bad_share(table: pd.DataFrame, low: float, high: float) -> float:
    """Weighted share of private firms with paybill above turnover."""

    staff = table[EMPLOYEES].to_numpy(np.float64)
    m = private(table) & (staff >= low) & (staff <= high)
    above = table[PAYBILL].to_numpy(np.float64) > table[TURNOVER].to_numpy(np.float64)
    return math.fsum(_w(table)[m & above]) / math.fsum(_w(table)[m])


def bad_share_employers(table: pd.DataFrame, low: float, high: float) -> float:
    """Weighted share of all employers (any status) with paybill above turnover."""

    staff = table[EMPLOYEES].to_numpy(np.float64)
    m = (staff >= max(low, 1)) & (staff <= high)
    above = table[PAYBILL].to_numpy(np.float64) > table[TURNOVER].to_numpy(np.float64)
    return math.fsum(_w(table)[m & above]) / math.fsum(_w(table)[m])


#: Ruling 7's bands for paybill above turnover (reported, never judged).
BAD_BANDS = {
    "1-9": (1, 9),
    "10-49": (10, 49),
    "50-249": (50, 249),
    "250-499": (250, 499),
    "500-999": (500, 999),
    "1000+": (1_000, math.inf),
}
LONDON = "E12000007"


def large_rows(table: pd.DataFrame) -> dict[str, float]:
    staff = table[EMPLOYEES].to_numpy(np.float64)
    m = private(table) & (staff >= 1_000)
    w = _w(table)[m]
    pay = np.sort(w * table[PAYBILL].to_numpy(np.float64)[m])
    return {
        "rows": int(m.sum()),
        "weight": float(w.sum()),
        "equal rows they stand for": float(w.sum() ** 2 / np.dot(w, w)),
        "top ten rows' share of their paybill": float(pay[-10:].sum() / pay.sum()),
    }


def by_group(
    ref: pd.DataFrame, step: pd.DataFrame, column: str
) -> dict[str, dict[str, float]]:
    """Private staff and paybill by a column, step / ref - 1."""

    out = {}
    for name in (EMPLOYEES, PAYBILL):
        a, b = (
            (t[name].astype(np.float64) * _w(t))[private(t)]
            .groupby(t[column].astype(str)[private(t)])
            .sum()
            for t in (ref, step)
        )
        out[name] = {str(k): float(b[k] / v - 1.0) for k, v in a.items() if v > 0}
    return out


def figures(
    ref: pd.DataFrame,
    step: pd.DataFrame,
    tax_ref: dict[str, Any],
    tax_step: dict[str, Any],
    record: dict[str, Any] | None,
    rd_record: dict[str, Any],
) -> dict[str, float]:
    off = officials(tax_ref)
    c_ref, c = tax_ref["components"], tax_step["components"]
    mine = private(step)
    over = np.maximum(step[PAYBILL] - step[TURNOVER], 0.0).to_numpy(np.float64)
    staff = {
        name: [
            math.fsum((_w(t) * t[EMPLOYEES].to_numpy(np.float64))[private(t) & keep(t)])
            for t in (ref, step)
        ]
        for name, keep in (
            ("all", lambda t: np.ones(len(t), dtype=bool)),
            ("1000+", lambda t: t[EMPLOYEES].to_numpy() >= 1_000),
        )
    }
    seven = _status(step) == 7
    ct = off["corporation_tax"]
    london = step["ons_region_code"].astype(str).to_numpy() == LONDON
    staff_w = _w(step) * step[EMPLOYEES].to_numpy(np.float64)
    by_band = {
        f"bad share, statuses 1-4, {name}": bad_share(step, low, high)
        for name, (low, high) in BAD_BANDS.items()
    } | {
        f"bad share, all employers, {name}": bad_share_employers(step, low, high)
        for name, (low, high) in BAD_BANDS.items()
    }
    return {
        **by_band,
        "London's share of private staff": math.fsum(staff_w[mine & london])
        / math.fsum(staff_w[mine]),
        "bad share, all with staff": bad_share(step, 1, math.inf),
        "bad share, 250-999": bad_share(step, 250, 999),
        "bad share, 1000+": bad_share(step, 1_000, math.inf),
        "paybill above turnover (£)": math.fsum((_w(step) * over)[mine]),
        "non-profits with paybill above turnover": math.fsum(
            _w(step)[seven & (over > 0)]
        ),
        "large claimants' R&D (£)": float(rd_record["model_large_expenditure_gbp"]),
        "CT before the credit / HMRC": c["ct"]["ct_before_credits"] / ct,
        "CT after the credit / HMRC": c["ct"]["ct"] / ct,
        "profit, change (£)": _total(step, step[PROFIT]) - _total(ref, ref[PROFIT]),
        "R&D credit (£)": c["ct"]["rd_expenditure_credit"],
        "R&D credit paid out in cash (£)": c["ct"]["rdec_excess_payable"],
        "claimants with profit above turnover": math.fsum(
            _w(step)[(step[RD] > 0) & (step[PROFIT] > step[TURNOVER])]
        ),
        "private staff, change": staff["all"][1] / staff["all"][0] - 1.0,
        "private staff at 1000+, change": staff["1000+"][1] / staff["1000+"][0] - 1.0,
        "division bands emptied": float(record["emptied_bands"]) if record else 0.0,
        "NIC after the allowance, change (£)": c["nic"]["ni_after_allowance"]
        - c_ref["nic"]["ni_after_allowance"],
        "levy, change (£)": c["levy"]["total"] - c_ref["levy"]["total"],
        "allowance cost, change (£)": c["ea"]["cost"] - c_ref["ea"]["cost"],
    }


def unexpected(values: dict[str, float], ranges: dict[str, tuple]) -> list[str]:
    return [
        f"{name}: {values[name]:.6g}, expected {low:g} to {high:g}"
        for name, (low, high) in ranges.items()
        if not low <= values[name] <= high
    ]


# --- conditions (section 6) ---------------------------------------------------


def same_rows(ref: pd.DataFrame, step: pd.DataFrame) -> bool:
    """P2: rows, ids, order and weights."""

    return len(ref) == len(step) and all(
        np.array_equal(ref[c].to_numpy(), step[c].to_numpy())
        for c in ("firm_id", "source_firm_id", "firm_weight", "base_weight")
    )


def column_conditions(ref: pd.DataFrame, step: pd.DataFrame) -> dict[str, Any]:
    """P3, P4, P8 (rows), P12 and P13."""

    if list(ref.columns) != list(step.columns):
        return {"P3 no unlisted column changes": False}
    mine, seven = private(ref), _status(ref) == 7
    status = _status(ref)
    differ = {c: t5._differing_rows(ref, step, c) for c in ref.columns}
    moved = {c: int(d.sum()) for c, d in differ.items() if d.any()}
    claims = step[RD].to_numpy(np.float64) > 0
    allowed = {
        **dict.fromkeys(P_COLUMNS, mine),
        **dict.fromkeys(P7_COLUMNS, mine | seven),
        RV: ref["firm_in_england"].to_numpy(bool),
        PROFIT: (status == 1) & claims,
    }
    public = np.isin(status, (5, 6))
    england = [
        math.fsum((_w(t) * t[RV].to_numpy(np.float64))[allowed[RV]])
        for t in (ref, step)
    ]
    old, new = ref[PROFIT].to_numpy(np.float64), step[PROFIT].to_numpy(np.float64)
    expected = np.maximum(old - 0.20 * step[RD].to_numpy(np.float64), 0.0)
    gap = np.abs(new - expected)[allowed[PROFIT]]
    scale = np.maximum(np.abs(old), 1.0)[allowed[PROFIT]]
    return {
        "P3 no unlisted column changes": not set(moved) - set(LISTED_COLUMNS)
        and all(ref[c].dtype == step[c].dtype for c in ref.columns),
        "P4 listed columns change only on their rows": not any(
            bool(np.any(differ[c] & ~allowed[c])) for c in LISTED_COLUMNS
        ),
        "P8 statuses 5-6 change in rateable value only": not any(
            bool(np.any(d & public)) for c, d in differ.items() if c != RV
        ),
        "P12 England's total rateable value": _close(england[0], england[1], 1e-6),
        "P13 the repair row by row": bool(np.all(gap <= TOL * scale))
        and not np.any((old != new) & ~allowed[PROFIT]),
        "rows that differ": moved,
    }


def public_taxes_unchanged(ref: pd.DataFrame, step: pd.DataFrame) -> bool:
    """P8: statuses 5-6 keep NIC, the allowance and the levy, row by row."""

    public = np.isin(_status(ref), (5, 6))
    a, b = uk_firm_tax_doubles(ref), uk_firm_tax_doubles(step)
    return all(
        np.array_equal(a[name][public], b[name][public])
        for name in (
            "firm_employer_ni_before_allowance",
            "firm_employer_ni",
            "employment_allowance",
            "apprenticeship_levy",
        )
    )


def receipt_differences(ref: dict[str, Any], step: dict[str, Any]) -> list[str]:
    """P7 and section 5's receipt list: what differs and should not."""

    bad = [
        key
        for key in sorted(set(ref) | set(step))
        if key not in RECEIPT_MAY_DIFFER and ref.get(key) != step.get(key)
    ]
    config = dict(step["config"])
    for flag, key in ((PAIRING_FLAG, PAIRING_KEY), (PROFIT_FLAG, PROFIT_KEY)):
        if config.pop(flag, None) is not True or flag in ref["config"]:
            bad.append(f"config.{flag}")
        if key in ref or key not in step:
            bad.append(f"{key} present only with its flag")
    if config != ref["config"]:
        bad.append("config")
    for key, may in (
        ("output", OUTPUT_MAY_DIFFER),
        ("uk_firm_headcount", HEADCOUNT_MAY_DIFFER),
        ("uk_firm_profit", {"weighted_profit_gbp"}),
    ):
        for sub in sorted(set(ref[key]) | set(step[key])):
            if sub not in may and ref[key].get(sub) != step[key].get(sub):
                bad.append(f"{key}.{sub}")
    return bad


# --- stage 0 ------------------------------------------------------------------


def p15_check(
    seed: int, args: argparse.Namespace, ref: pd.DataFrame, sources: dict[str, Any]
) -> dict[str, Any]:
    """P15: T10p's rule (``count_carry_reset_per_group`` False) on ``ref`` gives
    T10p's built ``ons_employment`` on every row. Read before any T10p-3
    figure."""

    path = args.t10p_builds / f"seed{seed}" / "step" / "uk_firms.parquet"
    if sha256_file(path) != T10P_PINS[seed]:
        raise StopError(f"{path} differs from its pin.")
    built = pd.read_parquet(path, columns=["firm_id", EMPLOYMENT])
    old_rule, _ = uk_firm_headcount_turnover_pairing_assignment(
        ref,
        industry_groups=sources["industry groups"],
        seed=seed,
        strength=UK_FIRM_PAIRING_STRENGTH,
        employment_column=EMPLOYMENT,
        division_column="firm_sic_division",
        count_carry_reset_per_group=False,
        national_preference=False,
    )
    same_ids = np.array_equal(built["firm_id"].to_numpy(), ref["firm_id"].to_numpy())
    differ = int(np.sum(old_rule != built[EMPLOYMENT].to_numpy()))
    return {
        "holds": bool(same_ids and differ == 0),
        "same ids and order": bool(same_ids),
        "rows that differ": differ,
        "T10p table": str(path),
    }


def p17_check(
    seed: int, args: argparse.Namespace, ref: pd.DataFrame, sources: dict[str, Any]
) -> dict[str, Any]:
    """P17: T10p-2's rule (``national_preference`` False, the reset on) on
    ``ref`` gives T10p-2's sealed stage 0 ``ons_employment`` on every row. Read
    before any T10p-3 figure."""

    path = args.t10p2_stage0 / f"seed{seed}.parquet"
    if sha256_file(path) != T10P2_STAGE0_PINS[seed]:
        raise StopError(f"{path} differs from its pin.")
    sealed = pd.read_parquet(path, columns=["firm_id", EMPLOYMENT])
    two, _ = uk_firm_headcount_turnover_pairing_assignment(
        ref,
        industry_groups=sources["industry groups"],
        seed=seed,
        strength=UK_FIRM_PAIRING_STRENGTH,
        employment_column=EMPLOYMENT,
        division_column="firm_sic_division",
        count_carry_reset_per_group=True,
        national_preference=False,
    )
    same_ids = np.array_equal(sealed["firm_id"].to_numpy(), ref["firm_id"].to_numpy())
    differ = int(np.sum(two != sealed[EMPLOYMENT].to_numpy()))
    return {
        "holds": bool(same_ids and differ == 0),
        "same ids and order": bool(same_ids),
        "rows that differ": differ,
        "T10p-2 stage 0 rows": str(path),
    }


def _ons_counts(table: pd.DataFrame, employment: np.ndarray) -> np.ndarray:
    mine = private(table)
    band = np.searchsorted(ONS_EDGES, employment, side="left")
    return np.bincount(band[mine], _w(table)[mine], minlength=len(ONS_LABELS))


def national_figures(
    seed: int,
    args: argparse.Namespace,
    ref: pd.DataFrame,
    step: pd.DataFrame,
    record: dict[str, Any],
    beside: dict[str, Any],
) -> dict[str, Any]:
    """Section 7's T10p-3 rows (report only): each ONS band's national move
    beside T10p's built and T10p-2's sealed figures; N at the end per status and
    ONS edge; the shares of definition 12's choices; F; and the cuts under
    definition 12 (i), forced and not."""

    old = ref[EMPLOYMENT].to_numpy()
    base = _ons_counts(ref, old)
    t10p = pd.read_parquet(
        args.t10p_builds / f"seed{seed}" / "step" / "uk_firms.parquet",
        columns=["firm_id", EMPLOYMENT],
    )
    t10p2 = pd.read_parquet(
        args.t10p2_stage0 / f"seed{seed}.parquet", columns=["firm_id", EMPLOYMENT]
    )
    for other in (t10p, t10p2):
        if not np.array_equal(other["firm_id"].to_numpy(), ref["firm_id"].to_numpy()):
            raise StopError(f"seed {seed}: ids differ from ref.")
    moves = {
        name: dict(zip(ONS_LABELS, (_ons_counts(ref, e) - base).tolist(), strict=True))
        for name, e in (
            ("T10p-3", step[EMPLOYMENT].to_numpy()),
            ("T10p built", t10p[EMPLOYMENT].to_numpy()),
            ("T10p-2 sealed stage 0", t10p2[EMPLOYMENT].to_numpy()),
        )
    }
    national = record["national_carry"]
    totals = {
        name: int(sum(v[name] for edges in national.values() for v in edges.values()))
        for name in (
            "both_allowed",
            "one_allowed",
            "national_choice_differs",
            "moved_up_forced",
            "moved_up_not_forced",
        )
    }
    reached = totals["both_allowed"] + totals["one_allowed"]
    both = totals["both_allowed"] / reached if reached else 0.0
    differs = totals["national_choice_differs"] / reached if reached else 0.0
    f = int(
        sum(
            v["forced"]
            for gs in record["group_carry"].values()
            for g in gs.values()
            for v in g["edges"].values()
        )
    )
    shown = {
        "both-allowed share": both,
        "national choice differs, share": differs,
        "national move, 100-249 band (firms)": moves["T10p-3"]["100-249"],
        "L3 worst cell (row weights)": beside["worst cell"]["miss in row weights"],
        "F per seed": f,
    }
    return {
        "figures": shown,
        "unexpected": unexpected(shown, T10P3_RANGES),
        "preference mostly idle": bool(both < IDLE_SHARE),
        "counts": totals,
        "national band moves (firms)": moves,
        "N at the end, ONS edges": {
            code: {str(e): edges[str(int(e))]["national_miss"] for e in ONS_EDGES}
            for code, edges in national.items()
        },
    }


def stage0_seed(
    seed: int,
    args: argparse.Namespace,
    sources: dict[str, Any],
    t5ph: dict[str, Any],
    p15: dict[str, Any],
    p17: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """One seed of stage 0. ``p15`` and ``p17`` have already held on every
    seed."""

    folder = args.t5ph_builds / f"seed{seed}"
    ref, receipt = load_pinned(folder / "step", REF_PINS[seed])
    before, before_receipt = load_pinned(folder / "ref", BEFORE_T5_PINS[seed])
    again, _ = chain(ref, sources, seed)
    wrong = compare_columns(again, ref, CHAIN_COLUMNS)
    if wrong:
        raise StopError(f"seed {seed}: the chain does not give ref back: {wrong}")
    tax_ref = t5._taxes(ref)
    p9 = t5.p9(tax_ref, t5ph[str(seed)]["step"])
    if not p9["holds"]:
        raise StopError(f"seed {seed}: P9 fails: {p9['detail']}")
    matched, record, records = match(ref, sources, seed, UK_FIRM_PAIRING_STRENGTH)
    both, net_record = repair(matched)
    repaired, _ = repair(ref)
    weaker, weaker_record, weaker_records = match(
        ref, sources, seed, REPORT_ONLY_STRENGTH
    )
    weaker, _ = repair(weaker)
    conditions = column_conditions(ref, both)
    conditions["P8 taxes of statuses 5-6"] = public_taxes_unchanged(ref, both)
    conditions["P15 both off give T10p's built headcounts"] = p15["holds"]
    conditions["P17 the preference off gives T10p-2's sealed headcounts"] = p17["holds"]
    failed = [k for k, v in conditions.items() if v is False]
    if failed:
        raise StopError(f"seed {seed}: {failed}")
    tax = {"ref": tax_ref, "step": t5._taxes(both), "before T5": t5._taxes(before)}
    key = "uk_firm_employment_allowance_takeup"
    take = {
        "ref": receipt[key],
        "step": records[key],
        "before T5": before_receipt[key],
    }
    rd_key = "uk_firm_rd_tax_credits"
    tables = {
        "now (T5-ph step)": (ref, None, receipt[rd_key]),
        "matching alone": (matched, record, records[rd_key]),
        "repair alone": (repaired, None, receipt[rd_key]),
        "both": (both, record, records[rd_key]),
        "both at strength 0.90 (report only)": (
            weaker,
            weaker_record,
            weaker_records[rd_key],
        ),
    }
    shown = {
        name: figures(ref, table, tax_ref, t5._taxes(table), rec, rd)
        for name, (table, rec, rd) in tables.items()
    }
    bpe = sources["bpe table 1"]
    judged = judge(ref, both, before, tax, take, sources, record)
    if not judged["P6 group carry"]["holds"]:
        raise StopError(f"seed {seed}: P6 fails: {judged['P6 group carry']}")
    return {
        "judged": judged,
        "P15": p15,
        "P17": p17,
        "T10p-3": national_figures(
            seed,
            args,
            ref,
            both,
            record,
            judged["L3 beside: F and B2 (printed only)"],
        ),
        "figures": shown,
        "unexpected": unexpected(shown["both"], RANGES),
        "unexpected without the repair": unexpected(
            shown["matching alone"], UNREPAIRED_RANGES
        ),
        "L1 at strength 0.90 (report only)": {
            k: v["ratio"] for k, v in turnover_per_employee(weaker, bpe).items()
        },
        "1000+ rows": {"ref": large_rows(ref), "step": large_rows(both)},
        "change by section": by_group(ref, both, "firm_sic_section"),
        "change by region": by_group(ref, both, "ons_region_code"),
        "conditions": conditions,
        "records": {PAIRING_KEY: record, PROFIT_KEY: net_record, **records},
        "tax totals": tax["step"],
    }, both[["firm_id", *LISTED_COLUMNS]]


def outcome(seeds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    failed = sorted(
        {
            line["line"]
            for seed in seeds.values()
            for line in seed["judged"]["lines"]
            if not line["passes"]
        }
    )
    mean = float(
        np.mean([s["figures"]["both"]["bad share, 1000+"] for s in seeds.values()])
    )
    low, high = MEAN_RANGES["bad share, 1000+"]
    large = {
        f"turnover per employee / BPE, {band}, three-seed mean ({name})": float(
            np.mean(
                [
                    s["judged"]["turnover per employee"][name][band]["ratio"]
                    for s in seeds.values()
                ]
            )
        )
        for band in ("250+", "1000+")
        for name in ("ref", "step")
    }
    employers = {
        f"bad share, {who}, 1000+, three-seed mean": float(
            np.mean(
                [
                    s["figures"]["both"][f"bad share, {who}, 1000+"]
                    for s in seeds.values()
                ]
            )
        )
        for who in ("statuses 1-4", "all employers")
    }
    idle = any(s["T10p-3"]["preference mostly idle"] for s in seeds.values())
    return {
        "passes": not failed,
        "failed lines": failed,
        "label": IDLE_LABEL if (idle and not failed) else None,
        "preference mostly idle on a seed": idle,
        "if a line misses": "T10p-3 fails and the headcount-only route is closed",
        "bad share, 1000+, three-seed mean": mean,
        **employers,
        "bad share, 1000+, as expected": bool(low <= mean <= high),
        **large,
    }


def run_stage0(args: argparse.Namespace) -> int:
    clean, _, commit = t5.clean_tree()
    if not clean:
        raise StopError("the working tree is not clean.")
    state = code_state()
    if not state["holds"]:
        raise StopError(f"files outside section 5 changed: {state}")
    out_dir = args.builds_dir / "stage0"
    if (args.notes / f"{STEM}-expected.json").exists():
        raise StopError("stage 0 is already sealed.")
    out_dir.mkdir(parents=True, exist_ok=True)
    sources, t5ph = read_sources(), load_t5ph_taxes(args.t5ph_results)
    out: dict[str, Any] = {
        "labels": list(LABELS),
        "commit": commit,
        "time": t5.utc_now(),
        "code": state,
        "seeds": {},
        "rows": {},
    }
    # P15 and P17 first, on every seed, before any T10p-3 figure is computed.
    p15s, p17s = {}, {}
    for seed in SEEDS:
        ref, _ = load_pinned(args.t5ph_builds / f"seed{seed}" / "step", REF_PINS[seed])
        p15s[seed] = p15_check(seed, args, ref, sources)
        if not p15s[seed]["holds"]:
            raise StopError(f"seed {seed}: P15 fails: {p15s[seed]}")
        print(f"stage 0, seed {seed}: P15 holds", file=sys.stderr)
        p17s[seed] = p17_check(seed, args, ref, sources)
        if not p17s[seed]["holds"]:
            raise StopError(f"seed {seed}: P17 fails: {p17s[seed]}")
        print(f"stage 0, seed {seed}: P17 holds", file=sys.stderr)
    out["P15"] = {str(k): v for k, v in p15s.items()}
    out["P17"] = {str(k): v for k, v in p17s.items()}
    for seed in SEEDS:
        out["seeds"][str(seed)], rows = stage0_seed(
            seed, args, sources, t5ph, p15s[seed], p17s[seed]
        )
        path = out_dir / f"seed{seed}.parquet"
        rows.to_parquet(path, index=False)
        out["rows"][str(seed)] = sha256_file(path)
        print(f"stage 0, seed {seed}: done", file=sys.stderr)
    out["outcome expected (not a verdict)"] = outcome(out["seeds"])
    path = out_dir / "expected.json"
    path.write_text(json.dumps(_jsonable(out), indent=1, allow_nan=False) + "\n")
    shutil.copyfile(path, args.notes / f"{STEM}-expected.json")
    (args.notes / f"{STEM}-stage0.md").write_text(
        render(out, f"{STEM}, stage 0: what the builds should give (no build run)")
    )
    print(f"expected.json sha256 {sha256_file(path)}")
    return 0


def load_sealed(args: argparse.Namespace) -> dict[str, Any]:
    path = args.builds_dir / "stage0" / "expected.json"
    sha = sha256_file(path)
    if sha != args.sealed_sha256 or sha != sha256_file(
        args.notes / f"{STEM}-expected.json"
    ):
        raise StopError("expected.json is not the sealed file.")
    sealed = json.loads(path.read_text())
    for seed, pin in sealed["rows"].items():
        if sha256_file(args.builds_dir / "stage0" / f"seed{seed}.parquet") != pin:
            raise StopError(f"stage 0 rows of seed {seed} differ from the seal.")
    return sealed


# --- builds and report --------------------------------------------------------


def build(seed: int, out: Path) -> None:
    """T5-ph's ``step`` recipe plus the two flags."""

    rules = MixDoubleRules()
    build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=out,
        rules=rules,
        config=_config(seed, rules),
        employment_allowance=True,
        bpe_mid_headcount=True,
        out_of_frame_no_employees=True,
        sut_input_ratio=True,
        legal_status_counts=True,
        public_headcount_by_industry_dir=t5.INDUSTRY_DIR,
        pay_by_size_dir=t5.PAY_BY_SIZE_DIR,
        pay_by_size_post_hoc=True,
        headcount_turnover_pairing=True,
        profit_net_of_rd_credit=True,
        **REFERENCE_DIRS,
    )


def run_builds(args: argparse.Namespace) -> int:
    sealed = load_sealed(args)
    clean, _, commit = t5.clean_tree()
    if not clean or commit != sealed["commit"]:
        raise StopError("builds need a clean tree at the sealed commit.")
    provenance: dict[str, Any] = {"commit": commit, "builds": {}}
    for seed in SEEDS:
        folder = args.builds_dir / f"seed{seed}" / "step"
        if folder.exists():
            raise StopError(f"{folder} exists; no build is repeated.")
        start, clock = t5.utc_now(), time.time()
        build(seed, folder)
        provenance["builds"][str(seed)] = {
            "start": start,
            "seconds": round(time.time() - clock, 1),
            "parquet sha256": sha256_file(folder / "uk_firms.parquet"),
            "receipt sha256": sha256_file(folder / "uk_firms.receipt.json"),
        }
        (args.builds_dir / "provenance.json").write_text(
            json.dumps(provenance, indent=1) + "\n"
        )
        print(f"seed {seed}: built in {time.time() - clock:.0f} s", file=sys.stderr)
    return run_report(args)


def build_flags_off(seed: int, out: Path) -> None:
    """T5-ph's ``step`` recipe with both flags off (P16)."""

    rules = MixDoubleRules()
    build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=out,
        rules=rules,
        config=_config(seed, rules),
        employment_allowance=True,
        bpe_mid_headcount=True,
        out_of_frame_no_employees=True,
        sut_input_ratio=True,
        legal_status_counts=True,
        public_headcount_by_industry_dir=t5.INDUSTRY_DIR,
        pay_by_size_dir=t5.PAY_BY_SIZE_DIR,
        pay_by_size_post_hoc=True,
        **REFERENCE_DIRS,
    )


P16_SEED = 42


def run_p16(args: argparse.Namespace) -> int:
    """P16: a thinned seed 42 build at the sealed commit with both flags off
    equals T5-ph's ``step`` table and receipt byte for byte."""

    sealed = load_sealed(args)
    clean, _, commit = t5.clean_tree()
    if not clean or commit != sealed["commit"]:
        raise StopError("P16 needs a clean tree at the sealed commit.")
    folder = args.builds_dir / "p16" / f"seed{P16_SEED}"
    if folder.exists():
        raise StopError(f"{folder} exists; no build is repeated.")
    start, clock = t5.utc_now(), time.time()
    build_flags_off(P16_SEED, folder)
    got = (
        sha256_file(folder / "uk_firms.parquet"),
        sha256_file(folder / "uk_firms.receipt.json"),
    )
    result = {
        "commit": commit,
        "start": start,
        "seconds": round(time.time() - clock, 1),
        "parquet sha256": got[0],
        "receipt sha256": got[1],
        "T5-ph step pins": list(REF_PINS[P16_SEED]),
        "holds": got == REF_PINS[P16_SEED],
    }
    (args.builds_dir / "p16.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0 if result["holds"] else 2


def report_seed(
    seed: int,
    args: argparse.Namespace,
    sources: dict[str, Any],
    t5ph: dict[str, Any],
    sealed: dict[str, Any],
    built: dict[str, str],
) -> dict[str, Any]:
    folder = args.t5ph_builds / f"seed{seed}"
    ref, r_receipt = load_pinned(folder / "step", REF_PINS[seed])
    before, b_receipt = load_pinned(folder / "ref", BEFORE_T5_PINS[seed])
    step, s_receipt = load_pinned(
        args.builds_dir / f"seed{seed}" / "step",
        (built["parquet sha256"], built["receipt sha256"]),
    )
    conditions: dict[str, Any] = {"P1 ref is T5-ph's step": True}
    conditions["P2 rows, ids, order and weights"] = same_rows(ref, step)
    if not conditions["P2 rows, ids, order and weights"]:
        return {"conditions": conditions}
    conditions |= column_conditions(ref, step)
    expected = sealed["seeds"][str(seed)]
    rows = pd.read_parquet(args.builds_dir / "stage0" / f"seed{seed}.parquet")
    tax = {name: t5._taxes(t) for name, t in (("ref", ref), ("step", step))}
    tax["before T5"] = t5._taxes(before)
    wrong = compare_columns(step, rows, LISTED_COLUMNS)
    records: list[str] = []
    for key, value in expected["records"].items():
        theirs = {k: v for k, v in s_receipt[key].items() if k in value}
        t5._compare_records(_jsonable(value), _jsonable(theirs), key, records, tol=TOL)
    conditions |= {
        "P5 rows equal stage 0": not wrong
        and np.array_equal(rows["firm_id"], step["firm_id"]),
        "P5 records equal stage 0": not records,
        "P5 taxes equal stage 0": not t5._tax_tie(
            tax["step"], expected["tax totals"], TOL
        ),
        "P6 the rule's stops hold": True,  # the build raises otherwise
        "P6 the receipt's group carry, worked out again": group_carry_check(
            ref,
            step,
            s_receipt[PAIRING_KEY],
            sources["industry groups"],
            table_12_cells(ref, step, sources["industry groups"]),
        )["holds"],
        "P7 receipts": not receipt_differences(r_receipt, s_receipt),
        "P8 taxes of statuses 5-6": public_taxes_unchanged(ref, step),
        "P9 ref's taxes equal T5-ph's policyengine-uk results": t5.p9(
            tax["ref"], t5ph[str(seed)]["step"]
        )["holds"],
    }
    key = "uk_firm_employment_allowance_takeup"
    take = {"ref": r_receipt[key], "step": s_receipt[key], "before T5": b_receipt[key]}
    rd = "uk_firm_rd_tax_credits"
    shown = {
        "now (T5-ph step)": figures(
            ref, ref, tax["ref"], tax["ref"], None, r_receipt[rd]
        ),
        "both": figures(
            ref, step, tax["ref"], tax["step"], s_receipt[PAIRING_KEY], s_receipt[rd]
        ),
    }
    return {
        "conditions": conditions,
        "differences": {
            "rows": wrong,
            "records": records[:20],
            "receipt": receipt_differences(r_receipt, s_receipt),
        },
        "judged": (
            judged := judge(
                ref, step, before, tax, take, sources, s_receipt[PAIRING_KEY]
            )
        ),
        "T10p-3": national_figures(
            seed,
            args,
            ref,
            step,
            s_receipt[PAIRING_KEY],
            judged["L3 beside: F and B2 (printed only)"],
        ),
        "figures": shown,
        "unexpected": unexpected(shown["both"], RANGES),
        "1000+ rows": {"ref": large_rows(ref), "step": large_rows(step)},
        "change by section": by_group(ref, step, "firm_sic_section"),
        "change by region": by_group(ref, step, "ons_region_code"),
        "records": {k: s_receipt[k] for k in (PAIRING_KEY, PROFIT_KEY)},
        "tax totals": tax["step"],
    }


def policyengine_uk_check(
    out: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """P11: the saved policyengine-uk check of each build against the doubles;
    VAT, the bank surcharge and the weights must equal T5-ph's."""

    doubles = peuk_check(
        [
            {
                "seed": seed,
                "step": {"receipt": {"uk_firm_tax_totals": s["tax totals"]}},
            }
            for seed, s in out["seeds"].items()
        ],
        args.builds_dir,
    )
    per_seed = {}
    for seed, result in doubles.items():
        if "missing" in result:
            per_seed[seed] = {"holds": False, "missing": True}
            continue
        mine = args.builds_dir / f"seed{seed}" / "step" / "check"
        theirs = args.t5ph_builds / f"seed{seed}" / "step" / "check"
        a, b = (
            json.loads((d / "results.json").read_text())["baseline"]
            for d in (theirs, mine)
        )
        same = {
            k: _close(float(a[k]), float(b[k]), 1e-12)
            for k in ("firm_vat", "bank_surcharge")
        }
        same["weights"] = (theirs / "weight_diagnostics.json").read_bytes() == (
            mine / "weight_diagnostics.json"
        ).read_bytes()
        per_seed[seed] = {
            "holds": bool(result["holds"]) and all(same.values()),
            "doubles": result,
            "unchanged": same,
        }
    return {"holds": all(v["holds"] for v in per_seed.values()), "seeds": per_seed}


def run_report(args: argparse.Namespace) -> int:
    sealed = load_sealed(args)
    sources, t5ph = read_sources(), load_t5ph_taxes(args.t5ph_results)
    provenance = json.loads((args.builds_dir / "provenance.json").read_text())
    clean, _, commit = t5.clean_tree()
    if not clean or not commit == provenance["commit"] == sealed["commit"]:
        raise StopError("the report needs a clean tree at the sealed, built commit.")
    state = code_state()
    out: dict[str, Any] = {
        "labels": list(LABELS),
        "commit": t5.git("rev-parse", "HEAD").strip(),
        "built at": provenance["commit"],
        "provenance": provenance,
        "code (P10: no fixture changes)": state,
        "seeds": {
            str(seed): report_seed(
                seed, args, sources, t5ph, sealed, provenance["builds"][str(seed)]
            )
            for seed in SEEDS
        },
    }
    failed = [
        f"seed {seed}: {name}"
        for seed, s in out["seeds"].items()
        for name, value in s["conditions"].items()
        if value is False
    ]
    if not state["holds"]:
        failed.append("P10 files outside section 5")
    p16_path = args.builds_dir / "p16.json"
    p16 = json.loads(p16_path.read_text()) if p16_path.exists() else None
    out["P16"] = p16
    if p16 is not None and (not p16["holds"] or p16["commit"] != sealed["commit"]):
        failed.append("P16 the flags-off build differs from T5-ph's step")
    if failed:
        out["outcome"] = {"judged": False, "failed conditions": failed}
        for s in out["seeds"].values():
            s.pop("judged", None)
    else:
        check = policyengine_uk_check(out, args)
        out["P11"] = check
        waiting = [k for k, v in check["seeds"].items() if v.get("missing")]
        if p16 is None:
            waiting.append("P16")
        if waiting:
            out["outcome"] = {
                "judged": False,
                "waiting for": f"P11 (the policyengine-uk check) or P16: {waiting}",
                "lines so far (not a verdict)": outcome(out["seeds"]),
            }
        elif not check["holds"]:
            failed = [
                f"seed {k}: P11 the policyengine-uk check"
                for k, v in check["seeds"].items()
                if not v["holds"]
            ]
            out["outcome"] = {"judged": False, "failed conditions": failed}
            for s in out["seeds"].values():
                s.pop("judged", None)
        else:
            out["outcome"] = {"judged": True, **outcome(out["seeds"])}
    path = args.builds_dir / "results.json"
    path.write_text(json.dumps(_jsonable(out), indent=1, allow_nan=False) + "\n")
    shutil.copyfile(path, args.notes / f"{STEM}-results.json")
    (args.notes / f"{STEM}-report.md").write_text(
        render(out, f"{STEM}: thinned builds, seeds 42, 43 and 44, and P16")
    )
    print(json.dumps(out["outcome"], indent=1))
    return 2 if failed else 0


def _number(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, int | float):
        if abs(value) >= 1e8:
            return f"£{value / 1e9:.2f}bn"
        return f"{value:,.4f}" if abs(value) < 100 else f"{value:,.0f}"
    return str(value)


def render(out: dict[str, Any], title: str) -> str:
    """The tables, in plain markdown."""

    seeds = out["seeds"]
    lines = [f"# {title}", "", f"Commit `{out['commit']}`.", ""]
    lines += [f"- {label}" for label in out["labels"]]
    lines += [
        "",
        "Note (Fable, 17 December, `tier2-T10p3-tie-ruling.md`): a status's first "
        "group gives the same cuts as T10p-2 only up to float-level ties.",
    ]
    if out.get("P16") is not None:
        lines += [
            "",
            f"P16 (seed 42, both flags off, against T5-ph's step): {out['P16']}",
        ]
    for key in ("outcome expected (not a verdict)", "outcome"):
        if key in out:
            lines += ["", f"## {key[0].upper()}{key[1:]}", ""]
            lines += [f"- {k}: {_number(v)}" for k, v in out[key].items()]
    lines += ["", "## Conditions", "", f"| Condition | {' | '.join(seeds)} |"]
    lines.append("|---|" + "---|" * len(seeds))
    names = list(next(iter(seeds.values()))["conditions"])
    for name in names:
        if name != "rows that differ":
            cells = [str(s["conditions"].get(name)) for s in seeds.values()]
            lines.append(f"| {name} | {' | '.join(cells)} |")
    judged = [s.get("judged") for s in seeds.values()]
    if all(judged):
        lines += ["", "## Lines", "", "| Line | Seed | Now | Step | Limits | Passes |"]
        lines.append("|---|---|---|---|---|---|")
        for i, line in enumerate(judged[0]["lines"]):
            for seed, j in zip(seeds, judged, strict=True):
                row = j["lines"][i]
                lines.append(
                    f"| {line['line']} | {seed} | {_number(row['ref'])} | "
                    f"{_number(row['step'])} | {row['limits']} | {row['passes']} |"
                )
        lines += ["", "## Reported, not judged", ""]
        variants = list(next(iter(seeds.values()))["figures"])
        lines.append(f"| Figure | Seed | {' | '.join(variants)} | Expected |")
        lines.append("|---|---|" + "---|" * (len(variants) + 1))
        for name in next(iter(seeds.values()))["figures"][variants[0]]:
            for seed, s in seeds.items():
                cells = [_number(s["figures"][v][name]) for v in variants]
                limits = RANGES.get(name) or MEAN_RANGES.get(name)
                shown = (
                    "" if limits is None else " to ".join(_number(x) for x in limits)
                )
                lines.append(f"| {name} | {seed} | {' | '.join(cells)} | {shown} |")
        lines += ["", "## Unexpected", ""]
        for seed, s in seeds.items():
            lines.append(f"- Seed {seed}: {'; '.join(s['unexpected']) or 'none'}")
            alone = s.get("unexpected without the repair")
            if alone is not None:
                lines.append(
                    f"- Seed {seed}, without the repair: {'; '.join(alone) or 'none'}"
                )
        lines += ["", "## Beside the lines, not judged", ""]
        lines.append(
            "Corporation tax after the credit is not like for like with HMRC's figure."
        )
        for seed, s in seeds.items():
            lines += ["", f"### Seed {seed}", ""]
            for row in s["judged"]["lines"]:
                if "before T5" in row:
                    lines.append(
                        f"- {row['line']}, before T5: {_number(row['before T5'])}"
                    )
            beside = s["judged"].get("L3 beside: F and B2 (printed only)")
            if beside:
                for name, value in beside.items():
                    if name != "cells above 2 row weights":
                        lines.append(f"- L3 beside (printed only), {name}: {value}")
                for name, value in beside["cells above 2 row weights"].items():
                    lines.append(f"- L3 cell above 2 row weights: {name}: {value}")
            carry = s["judged"].get("P6 group carry")
            if carry:
                lines.append(f"- P6 group carry, worked out again: {carry}")
            if "P15" in s:
                lines.append(f"- P15: {s['P15']}")
            if "P17" in s:
                lines.append(f"- P17: {s['P17']}")
            three = s.get("T10p-3")
            if three:
                for name, value in three["figures"].items():
                    limits = T10P3_RANGES[name]
                    lines.append(
                        f"- T10p-3 (report only), {name}: {_number(value)} "
                        f"(expected {_number(limits[0])} to {_number(limits[1])})"
                    )
                lines.append(
                    "- T10p-3 unexpected: " + ("; ".join(three["unexpected"]) or "none")
                )
                lines.append(
                    f"- T10p-3 preference mostly idle: {three['preference mostly idle']}"
                )
                lines.append(f"- T10p-3 choice counts: {three['counts']}")
                for name, row in three["national band moves (firms)"].items():
                    shown = ", ".join(f"{k} {v:+.1f}" for k, v in row.items())
                    lines.append(f"- national band moves, {name}: {shown}")
                for code, row in three["N at the end, ONS edges"].items():
                    shown = ", ".join(f"{k} {v:+.2f}" for k, v in row.items())
                    lines.append(f"- N at the end, status {code}: {shown}")
            tpe = s["judged"]["turnover per employee"]
            shown = ", ".join(
                f"{band} {tpe['ref'][band]['turnover / BPE']:.4f} -> "
                f"{tpe['step'][band]['turnover / BPE']:.4f}"
                for band in tpe["step"]
            )
            lines.append(
                f"- private turnover / BPE by size band (ref -> step): {shown}"
            )
            cells = s["judged"]["Table 12 cells"]
            for name in (
                "worst cell",
                "largest miss (firms)",
                "T3's yardstick (not judged): worst ratio",
                "T3's yardstick (not judged): cells above 2",
            ):
                lines.append(f"- L3, {name}: {_number(cells[name])}")
            weaker = s.get("L1 at strength 0.90 (report only)")
            if weaker is not None:
                shown = ", ".join(f"{b} {weaker[b]:.4f}" for b in L1_BANDS)
                lines.append(f"- L1 at strength 0.90 (report only): {shown}")
            for name, row in s["1000+ rows"].items():
                shown = ", ".join(f"{k} {_number(v)}" for k, v in row.items())
                lines.append(f"- 1000+ rows, {name}: {shown}")
            for name in ("change by section", "change by region"):
                for column, row in s[name].items():
                    shown = ", ".join(f"{k} {v:+.2%}" for k, v in row.items())
                    lines.append(f"- {name}, {column}: {shown}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage0", action="store_true")
    mode.add_argument("--builds", action="store_true")
    mode.add_argument("--p16", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    parser.add_argument("--t5ph-builds", type=Path, required=True)
    parser.add_argument("--t5ph-results", type=Path, required=True)
    parser.add_argument("--t10p-builds", type=Path, required=True)
    parser.add_argument("--t10p2-stage0", type=Path, required=True)
    parser.add_argument("--builds-dir", type=Path, required=True)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--sealed-sha256")
    args = parser.parse_args(argv)
    run = (
        run_stage0
        if args.stage0
        else run_builds
        if args.builds
        else run_p16
        if args.p16
        else run_report
    )
    try:
        return run(args)
    except StopError as stop:
        print(f"STOP: {stop}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

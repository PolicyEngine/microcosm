#!/usr/bin/env python3
"""Impute MEPS medical spending by payer onto a built US dataset's persons.

Reads a US H5 and writes two kinds of file to ``--out``:

- ``meps_medical_spending.parquet``: one row per person, keyed by ``person_id``,
  with the payer amounts, the MEPS donor id and the match rung. Person-level
  data: keep it local.
- ``meps_medical_spending_receipt.json`` and ``meps_medical_spending_tables.md``:
  aggregates only, with the dataset, donor and source identities behind them.

The H5 is never changed. Each ``--asec-source YEAR=PATH`` names the pinned
Census ASEC archive (or its person CSV) for one pooled income year. See
``docs/us-meps-medical-spending.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.us_runtime.meps_medical_spending import (
    AGE_GROUPS,
    MEPS_HC_2024,
    MINIMUM_DONORS,
    SPENDING_COLUMNS,
    TOTAL_COLUMN,
    expected_medical_spending,
    fetch_meps_public_file,
    impute_meps_medical_spending,
    load_medical_spending_anchors,
    load_meps_medical_spending_donors,
    medicaid_eligibility_group,
    national_accounts_by_age,
    national_accounts_in_meps_scope,
    payer_age_table,
    person_medical_spending_predictors,
)
from microcosm.build.us_runtime.spm_role_source import ASEC_SPM_ROLE_SOURCES

MEDICAID = "meps_medicaid_paid_medical_spending"
LABELS = {
    "meps_out_of_pocket_medical_spending": "Out of pocket",
    "meps_private_paid_medical_spending": "Private insurance",
    "meps_medicare_paid_medical_spending": "Medicare",
    "meps_medicaid_paid_medical_spending": "Medicaid and CHIP",
    "meps_other_paid_medical_spending": "Other payers",
    TOTAL_COLUMN: "Total",
}
MACPAC_GROUPS = ("child", "adult", "disabled", "aged")
_PERSON_COLUMNS = [
    "person_id",
    "person_household_id",
    "source_year",
    "PERIDNUM",
    "source_household_id",
    "P_SEQ",
    "A_LINENO",
    "A_AGE",
]


def _asec_source(text: str) -> tuple[int, Path]:
    year, separator, path = text.partition("=")
    if not separator or not year.isdigit():
        raise argparse.ArgumentTypeError("use YEAR=PATH")
    return int(year), Path(path).expanduser()


def read_persons(dataset: Path) -> pd.DataFrame:
    """Read the identity columns and each person's household weight."""

    with pd.HDFStore(dataset, mode="r") as store:
        year = int(pd.Series(store["_time_period"]).iloc[0])
        persons = store["person"][_PERSON_COLUMNS].reset_index(drop=True)
        weights = store["household"].set_index("household_id")["household_weight"]
    if year != MEPS_HC_2024.year:
        raise ValueError(
            f"Dataset is for {year}; the donor file holds {MEPS_HC_2024.year} "
            "spending and no uprating is defined."
        )
    persons["weight"] = persons.person_household_id.map(weights)
    if persons.weight.isna().any() or not persons.person_id.is_unique:
        raise ValueError("Every person needs a unique id and a household weight.")
    return persons


def comparison_tables(
    *,
    imputed: pd.DataFrame,
    expected: pd.DataFrame,
    weight: pd.Series,
    age: pd.Series,
    predictors: pd.DataFrame,
    donors: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Compare imputed totals with MEPS and with the published totals."""

    donor_totals = payer_age_table(donors, donors.weight, donors.age)
    rematched = expected_medical_spending(donors, donors)
    rematched_totals = payer_age_table(rematched, donors.weight, donors.age)
    imputed_totals = payer_age_table(imputed, weight, age)
    accounts = national_accounts_in_meps_scope()
    by_payer = pd.DataFrame(
        {
            "MEPS respondents": donor_totals["all"],
            "MEPS matched to itself": rematched_totals["all"],
            "Imputed, mean over donors": payer_age_table(expected, weight, age)["all"],
            "Imputed, drawn": imputed_totals["all"],
            "National accounts, MEPS scope": accounts["in_meps_scope"],
            "National accounts, published": accounts["as_published"],
        }
    )
    drawn = by_payer["Imputed, drawn"]
    by_payer["Drawn / accounts in scope"] = drawn / accounts["in_meps_scope"]
    by_payer["Drawn / accounts published"] = drawn / accounts["as_published"]

    def group_sum(amount: pd.Series, rows: pd.DataFrame, years: pd.Series):
        totals = amount.groupby(medicaid_eligibility_group(rows, years)).sum() / 1e9
        return totals.reindex(MACPAC_GROUPS, fill_value=0.0)

    by_group = pd.DataFrame(
        {
            "MEPS respondents": group_sum(
                donors[MEDICAID] * donors.weight, donors, donors.age
            ),
            "Imputed, drawn": group_sum(imputed[MEDICAID] * weight, predictors, age),
            "MACPAC, fiscal 2024": pd.Series(
                load_medical_spending_anchors()["macpac_fiscal_year_2024"]["billions"]
            ),
        }
    ).loc[list(MACPAC_GROUPS)]
    by_group.loc["all"] = by_group.sum()
    by_group["Drawn / MACPAC"] = (
        by_group["Imputed, drawn"] / by_group["MACPAC, fiscal 2024"]
    )

    def people(rows: pd.DataFrame, weights: pd.Series) -> dict[str, float]:
        held = rows.coverage
        return {
            "All": weights.sum() / 1e6,
            "Medicaid or CHIP": weights[held.isin((4, 5, 6, 7))].sum() / 1e6,
            "Medicare": weights[held.isin((2, 3, 6, 7))].sum() / 1e6,
            "Private": weights[held.isin((1, 3, 5, 7))].sum() / 1e6,
            "TRICARE, CHAMPVA or VA": weights[held.eq(8)].sum() / 1e6,
            "Other public program": weights[held.eq(16)].sum() / 1e6,
            "No coverage": weights[held.eq(0)].sum() / 1e6,
            "Fair or poor health": weights[rows.poor_health.eq(1)].sum() / 1e6,
            "Disabled, 15 and over": weights[rows.disabled.eq(1)].sum() / 1e6,
            "SSI": weights[rows.ssi.eq(1)].sum() / 1e6,
        }

    return {
        "payer": by_payer.rename(index=LABELS),
        "age_imputed": imputed_totals.rename(index=LABELS),
        "age_meps": donor_totals.rename(index=LABELS),
        "age_meps_rematched": rematched_totals.rename(index=LABELS),
        "age_accounts": national_accounts_by_age().rename(index=LABELS),
        "medicaid_group": by_group.rename(index=str.capitalize),
        "people": pd.DataFrame(
            {
                "MEPS respondents": people(donors, donors.weight),
                "Dataset": people(predictors, weight),
            }
        ),
    }


def markdown(table: pd.DataFrame, digits: int = 1) -> str:
    """Render one table, ratios to two decimals."""

    def cell(column: str, value: float) -> str:
        return f"{value:.2f}" if "/" in column else f"{value:,.{digits}f}"

    lines = [
        "| | " + " | ".join(table.columns) + " |",
        "|---|" + "---:|" * len(table.columns),
    ]
    for label, row in table.iterrows():
        cells = [cell(column, row[column]) for column in table.columns]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(tables: dict[str, pd.DataFrame], stamp: str) -> str:
    ages = [label for label, _start in AGE_GROUPS] + ["all"]

    def compare(name: str, reference: str) -> str:
        values, against = tables[name], tables[reference]
        lines = ["| | " + " | ".join(ages) + " |", "|---|" + "---:|" * len(ages)]
        for payer in values.index:
            cells = [
                f"{value:,.1f} / {other:,.1f} "
                + (f"({value / other:.2f})" if other else "(n/a)")
                for value, other in zip(
                    values.loc[payer, ages], against.loc[payer, ages], strict=True
                )
            ]
            lines.append(f"| {payer} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    by_age = compare("age_imputed", "age_accounts")
    by_age_rematched = compare("age_meps_rematched", "age_meps")
    return "\n\n".join(
        [
            stamp,
            "## By payer, $ billions, 2024",
            markdown(tables["payer"]),
            "## By payer and age, $ billions, 2024: imputed / accounts (ratio)",
            "The accounts side is constructed: each payer's published 2024 total, "
            "spread by its published 2020 age shares, with all of CHIP in ages 0-18. "
            "It includes care outside MEPS's scope.",
            by_age,
            "## By payer and age, $ billions, 2024: MEPS matched to itself / MEPS "
            "(ratio)",
            by_age_rematched,
            "## Medicaid by approximate eligibility group, $ billions",
            markdown(tables["medicaid_group"]),
            "## People by matching class, millions",
            "These are the classes the stage matches on, not each survey's own "
            "coverage counts. Under 19, Medicare alone counts as Medicaid and beside "
            "other coverage is ignored. The last three coverage rows hold people with "
            "none of the coverage above them, each in the first row that applies. A "
            "newborn with no answer for the year is classed by coverage at interview.",
            markdown(tables["people"]),
        ]
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _commit() -> str:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).resolve().parent,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--build-id", required=True, help="build the H5 belongs to")
    parser.add_argument(
        "--asec-source", type=_asec_source, action="append", required=True
    )
    parser.add_argument("--meps-source", type=Path, help="local copy of h256dta.zip")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    donors = load_meps_medical_spending_donors(
        fetch_meps_public_file(source=args.meps_source)
    )
    persons = read_persons(args.dataset)
    predictors = person_medical_spending_predictors(persons, dict(args.asec_source))
    identity = persons.source_year.astype(str) + ":" + persons.PERIDNUM.astype(str)
    imputed = impute_meps_medical_spending(predictors, donors, identity, seed=args.seed)
    tables = comparison_tables(
        imputed=imputed,
        expected=expected_medical_spending(predictors, donors),
        weight=persons.weight,
        age=persons.A_AGE,
        predictors=predictors,
        donors=donors,
    )

    receipt: dict[str, Any] = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "microcosm_commit": _commit(),
        "build_id": args.build_id,
        "dataset_sha256": _sha256(args.dataset),
        "donor_file": MEPS_HC_2024.name,
        "donor_member_sha256": MEPS_HC_2024.member_sha256,
        "asec_archive_sha256": {
            str(year): ASEC_SPM_ROLE_SOURCES[year].archive_sha256
            for year in sorted(persons.source_year.unique().tolist())
        },
        "seed": args.seed,
        "minimum_donors": MINIMUM_DONORS,
        "persons": len(persons),
        "distinct_respondents": int(identity.nunique()),
        "distinct_donors": int(imputed.meps_person_id.nunique()),
        "weighted_share_by_rung": (
            persons.weight.groupby(imputed.meps_match_rung).sum() / persons.weight.sum()
        )
        .round(5)
        .to_dict(),
        "anchors": load_medical_spending_anchors(),
        "tables": {
            name: json.loads(table.round(4).to_json(orient="index"))
            for name, table in tables.items()
        },
    }
    stamp = (
        f"Dataset build `{args.build_id}`; donors MEPS {MEPS_HC_2024.name}; "
        f"microcosm `{receipt['microcosm_commit'][:12]}`; run {receipt['generated']}."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    companion = imputed.assign(person_id=persons.person_id)[
        ["person_id", *SPENDING_COLUMNS, "meps_person_id", "meps_match_rung"]
    ]
    companion.to_parquet(args.out / "meps_medical_spending.parquet", index=False)
    (args.out / "meps_medical_spending_receipt.json").write_text(
        json.dumps(receipt, indent=1) + "\n", encoding="utf-8"
    )
    report = render(tables, stamp)
    (args.out / "meps_medical_spending_tables.md").write_text(
        report + "\n", encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()

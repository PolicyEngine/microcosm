#!/usr/bin/env python3
"""Impute MEPS medical spending by payer onto a built US dataset's persons.

Reads a US H5 and writes two kinds of file to ``--out``:

- ``meps_medical_spending.parquet``: one row per person, keyed by ``person_id``,
  with the payer amounts, the MEPS donor id and the match rung. Each row holds one
  MEPS respondent's amounts, so this file must not go into a public repository,
  release or pull request. ``--out`` refuses a path inside a git working copy.
- ``meps_medical_spending_receipt.json`` and ``meps_medical_spending_tables.md``:
  aggregates only, with the dataset, donor and source identities behind them.

The H5 is never changed. Each ``--asec-source YEAR=PATH`` names the pinned
Census ASEC archive (or its person CSV) for one pooled income year. ``--coverage``
is the folder ``tools/build_us_calculated_health_coverage.py`` wrote for the same H5:
people are matched on the coverage PolicyEngine-US calculates for them. See
``docs/us-meps-medical-spending.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.meps_medical_spending import (
    AGE_GROUPS,
    MEPS_HC_2024,
    MINIMUM_DONORS,
    MINIMUM_REPORTED_RESPONDENTS,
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
    read_calculated_coverage,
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


def _private_directory(text: str) -> Path:
    """Refuse a directory that git could pick up, because person rows go there."""

    path = Path(text).expanduser().resolve()
    for folder in (path, *path.parents):
        if (folder / ".git").exists():
            raise argparse.ArgumentTypeError(
                f"{path} is inside the git working copy {folder}; the person file "
                "must stay out of repositories"
            )
    return path


def _write_person_file(rows: pd.DataFrame, path: Path) -> None:
    """Write beside ``path``, then move it there: a link at that name is replaced,
    never followed, and a failed write leaves the old file."""

    _private_directory(str(path.parent))  # A repository may have appeared since.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".meps-") as folder:
        new = Path(folder) / path.name
        rows.to_parquet(new, index=False)
        os.replace(new, path)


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


def enough_respondents(spending: pd.DataFrame, group: np.ndarray) -> pd.DataFrame:
    """Say which payer-by-group cells rest on enough MEPS respondents to report.

    A cell needs :data:`MINIMUM_REPORTED_RESPONDENTS` distinct respondents with a
    positive amount. Column "all" pools the groups.
    """

    counts = {}
    for payer in SPENDING_COLUMNS:
        paid = spending[payer].to_numpy() > 0
        ids = spending.meps_person_id[paid]
        by_group = ids.groupby(np.asarray(group)[paid]).nunique()
        counts[payer] = by_group.to_dict() | {"all": ids.nunique()}
    return (
        pd.DataFrame.from_dict(counts, orient="index")
        .fillna(0)
        .ge(MINIMUM_REPORTED_RESPONDENTS)
    )


def comparison_tables(
    *,
    imputed: pd.DataFrame,
    expected: pd.DataFrame,
    weight: pd.Series,
    age: pd.Series,
    predictors: pd.DataFrame,
    donors: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Compare imputed totals with MEPS and with the published totals.

    A cell resting on too few MEPS respondents is missing. It still counts in the
    totals around it.
    """

    def by_age(spending: pd.DataFrame, weights, ages, behind: pd.DataFrame):
        labels = np.array([label for label, _start in AGE_GROUPS])
        band = labels[np.digitize(ages, [start for _, start in AGE_GROUPS[1:]])]
        table = payer_age_table(spending, weights, ages)
        enough = enough_respondents(behind, band)
        return table.where(enough.reindex(columns=table.columns, fill_value=False))

    donor_totals = by_age(donors, donors.weight, donors.age, donors)
    rematched = expected_medical_spending(donors, donors)
    rematched_totals = by_age(rematched, donors.weight, donors.age, donors)
    imputed_totals = by_age(imputed, weight, age, imputed)
    # The drawn donors are among those the mean covers, so a mean is shown only
    # where the draw alone rests on enough of them.
    mean = payer_age_table(expected, weight, age)["all"]
    mean = mean.where(imputed_totals["all"].notna())
    accounts = national_accounts_in_meps_scope()
    by_payer = pd.DataFrame(
        {
            "MEPS respondents": donor_totals["all"],
            "MEPS matched to itself": rematched_totals["all"],
            "Imputed, mean over donors": mean,
            "Imputed, drawn": imputed_totals["all"],
            "National accounts, MEPS scope": accounts["in_meps_scope"],
            "National accounts, published": accounts["as_published"],
        }
    )
    drawn = by_payer["Imputed, drawn"]
    by_payer["Drawn / accounts in scope"] = drawn / accounts["in_meps_scope"]
    by_payer["Drawn / accounts published"] = drawn / accounts["as_published"]

    def by_eligibility(spending: pd.DataFrame, weights, rows, ages) -> pd.Series:
        group = medicaid_eligibility_group(rows, ages)
        totals = (spending[MEDICAID] * weights).groupby(group).sum() / 1e9
        totals = totals.reindex(MACPAC_GROUPS, fill_value=0.0)
        totals["all"] = totals.sum()
        enough = enough_respondents(spending, group).loc[MEDICAID]
        return totals.where(enough.reindex(totals.index, fill_value=False))

    macpac = pd.Series(
        load_medical_spending_anchors()["macpac_fiscal_year_2024"]["billions"]
    )
    macpac["all"] = macpac.sum()
    by_group = pd.DataFrame(
        {
            "MEPS respondents": by_eligibility(
                donors, donors.weight, donors, donors.age
            ),
            "Imputed, drawn": by_eligibility(imputed, weight, predictors, age),
            "MACPAC, fiscal 2024": macpac,
        }
    ).loc[[*MACPAC_GROUPS, "all"]]
    by_group["Drawn / MACPAC"] = (
        by_group["Imputed, drawn"] / by_group["MACPAC, fiscal 2024"]
    )

    def people(rows: pd.DataFrame, weights: pd.Series, least: int) -> pd.Series:
        held = rows.coverage
        classes = pd.DataFrame(
            {
                "All": held.ge(0),
                "Medicaid or CHIP": held.isin((4, 5, 6, 7)),
                "Medicare": held.isin((2, 3, 6, 7)),
                "Private": held.isin((1, 3, 5, 7)),
                "TRICARE, CHAMPVA or VA": held.eq(8),
                "Other public program": held.eq(16),
                "No coverage": held.eq(0),
                "Fair or poor health": rows.poor_health.eq(1),
                "Disabled, 15 and over": rows.disabled.eq(1),
                "SSI": rows.ssi.eq(1),
            }
        )
        millions = classes.mul(weights, axis=0).sum() / 1e6
        return millions.where(classes.sum() >= least)

    return {
        "payer": by_payer.rename(index=LABELS),
        "age_imputed": imputed_totals.rename(index=LABELS),
        "age_meps": donor_totals.rename(index=LABELS),
        "age_meps_rematched": rematched_totals.rename(index=LABELS),
        "age_accounts": national_accounts_by_age().rename(index=LABELS),
        "medicaid_group": by_group.rename(index=str.capitalize),
        "people": pd.DataFrame(
            {
                "MEPS respondents": people(
                    donors, donors.weight, MINIMUM_REPORTED_RESPONDENTS
                ),
                "Dataset": people(predictors, weight, 0),
            }
        ),
    }


TOO_FEW = "too few"


def markdown(table: pd.DataFrame, digits: int = 1) -> str:
    """Render one table, ratios to two decimals."""

    def cell(column: str, value: float) -> str:
        if pd.isna(value):
            return TOO_FEW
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

    def pair(value: float, other: float) -> str:
        shown = [TOO_FEW if pd.isna(v) else f"{v:,.1f}" for v in (value, other)]
        if TOO_FEW in shown:
            return " / ".join(shown)
        return f"{shown[0]} / {shown[1]} ({value / other:.2f})"

    def compare(name: str, reference: str) -> str:
        values, against = tables[name], tables[reference]
        lines = ["| | " + " | ".join(ages) + " |", "|---|" + "---:|" * len(ages)]
        for payer in values.index:
            cells = [
                pair(value, other)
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
            f'"{TOO_FEW.capitalize()}" marks a cell resting on fewer than '
            f"{MINIMUM_REPORTED_RESPONDENTS} MEPS respondents with a positive amount. "
            "AHRQ asks for at least that many sample persons behind a published MEPS "
            "estimate. Totals include the cell. The mean over donors is hidden wherever "
            "the draw is, even if enough respondents stand behind the mean itself.",
            "AHRQ also asks for a warning where a standard error is 30% to 50% of the "
            "estimate. These tables carry no standard errors, so they mark no such "
            "figure. `holdout.json` has the relative standard errors of the MEPS totals "
            "by payer and age and of Medicaid by eligibility group, not of the all-age "
            "totals, the imputed figures or the ratios. "
            "`docs/us-meps-medical-spending.md` lists those that need the warning.",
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
            "none of the coverage above them, each in the first row that applies. In the "
            "dataset, Medicaid, CHIP, Medicare, Marketplace coverage and SSI are what "
            "PolicyEngine-US calculates, not what people reported. Full-price "
            "Marketplace plans stay as reported where the dataset has no take-up flag "
            "for them.",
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
    parser.add_argument(
        "--coverage",
        type=Path,
        required=True,
        help="folder of build_us_calculated_health_coverage.py's output for the H5",
    )
    parser.add_argument("--meps-source", type=Path, help="local copy of h256dta.zip")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=_private_directory,
        required=True,
        help="directory outside any git working copy",
    )
    args = parser.parse_args()

    donors = load_meps_medical_spending_donors(
        fetch_meps_public_file(source=args.meps_source)
    )
    persons = read_persons(args.dataset)
    dataset_sha256 = _sha256(args.dataset)
    calculated, engine = read_calculated_coverage(
        args.coverage, persons.person_id, dataset_sha256
    )
    predictors = person_medical_spending_predictors(
        persons, dict(args.asec_source), calculated
    )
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
        "dataset_sha256": dataset_sha256,
        "calculated_coverage": engine,
        "donor_file": MEPS_HC_2024.name,
        "donor_member_sha256": MEPS_HC_2024.member_sha256,
        "asec_archive_sha256": {
            str(year): ASEC_SPM_ROLE_SOURCES[year].archive_sha256
            for year in sorted(persons.source_year.unique().tolist())
        },
        "seed": args.seed,
        "minimum_donors": MINIMUM_DONORS,
        "minimum_reported_respondents": MINIMUM_REPORTED_RESPONDENTS,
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
        f"Dataset build `{args.build_id}`; coverage calculated with policyengine-us "
        f"{engine['policyengine_us']}; donors MEPS {MEPS_HC_2024.name}; "
        f"microcosm `{receipt['microcosm_commit'][:12]}`; run {receipt['generated']}."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    companion = imputed.assign(person_id=persons.person_id)[
        ["person_id", *SPENDING_COLUMNS, "meps_person_id", "meps_match_rung"]
    ]
    _write_person_file(companion, args.out / "meps_medical_spending.parquet")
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

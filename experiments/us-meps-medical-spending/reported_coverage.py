"""Compare the match on calculated coverage with the earlier match on CPS answers.

The stage first matched people on the Medicaid, CHIP, Medicare, Marketplace coverage
and SSI they reported to the CPS (microcosm#2470). It now matches on what
PolicyEngine-US calculates. This script runs both on one dataset, by handing the
stage the CPS answers in place of the calculated ones, and checks that they still
give the totals merged in #2470. It then switches one program at a time.

Nothing else reads the CPS answers to these questions. Run from the repository root,
with the same inputs as ``tools/build_us_meps_medical_spending.py``:

    uv run python experiments/us-meps-medical-spending/reported_coverage.py \
        --dataset H5 --build-id ID --asec-source 2023=ZIP ... --coverage DIR --out DIR

It writes group results only, to ``reported_coverage.json`` and
``reported_coverage.md``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.meps_medical_spending import (
    AGE_GROUPS,
    CALCULATED_COLUMNS,
    CALCULATED_COVERAGE,
    MARKETPLACE_COLUMN,
    MINIMUM_REPORTED_RESPONDENTS,
    SPENDING_COLUMNS,
    expected_medical_spending,
    fetch_meps_public_file,
    impute_meps_medical_spending,
    load_meps_medical_spending_donors,
    payer_age_table,
    person_medical_spending_predictors,
    read_calculated_coverage,
)
from microcosm.build.us_runtime.spm_role_source import (
    ASEC_SPM_ROLE_SOURCES,
    read_pinned_asec_person_columns,
)

_TOOL = (
    Path(__file__).parents[2] / "tools" / "build_us_meps_medical_spending.py"
).resolve()
#: Engine variable -> the CPS answers for the year that stand in for it, each with
#: the answer at interview for a person born after the year. The two state programs
#: have no CPS item of their own.
ANSWERS: dict[str, dict[str, str]] = {
    "medicaid_enrolled": {"CAID": "NOW_CAID"},
    "chip_enrolled": {"PCHIP": "NOW_PCHIP"},
    "basic_health_program_enrolled": {},
    "or_healthier_oregon_eligible": {},
    "medicare_enrolled": {"MCARE": "NOW_MCARE"},
    "person_receives_aca": {"MRKS": "NOW_MRKS"},
    "ssi": {"SSI_YN": "SSI_YN"},
}
#: Drawn totals of the merged results, in $ billions, at microcosm 96988b9c0b15 on
#: dataset 23f749c812fc with seed 0.
MERGED_DATASET = "23f749c812fca2c4674a51ec82d9e03c223816d26f72f3617f3856d602647f08"
MERGED_TOTALS = (386.6644, 1146.8635, 698.8392, 376.7035, 143.7650, 2752.8357)
CLASSES: dict[int, str] = {
    0: "No coverage",
    1: "Private",
    2: "Medicare",
    3: "Private and Medicare",
    4: "Medicaid",
    5: "Private and Medicaid",
    6: "Medicare and Medicaid",
    7: "Private, Medicare and Medicaid",
    8: "TRICARE, CHAMPVA or VA",
    16: "Other public program",
}
REPORTED, CALCULATED = "Reported", "Calculated"


def reported_coverage(
    persons: pd.DataFrame, asec_sources: Mapping[int, Path]
) -> pd.DataFrame:
    """The CPS answers, in the columns the engine's values come in."""

    direct = {"DIR": "NOW_DIR", "MRKUN": "NOW_MRKUN", "NONM": "NOW_NONM"}
    items = direct | {k: v for given in ANSWERS.values() for k, v in given.items()}
    parts = []
    for year, group in persons.groupby("source_year"):
        raw, _form = read_pinned_asec_person_columns(
            asec_sources[year],
            ASEC_SPM_ROLE_SOURCES[year],
            f"ASEC income year {year}",
            tuple(dict.fromkeys(["PERIDNUM", *items, *items.values()])),
        )
        raw = raw.set_index(raw.PERIDNUM.astype(str)).loc[group.PERIDNUM.astype(str)]
        yes = pd.DataFrame(
            {
                item: raw[item].mask(raw[item].eq(0), raw[now]).eq(1)
                for item, now in items.items()
            }
        )
        split = yes.MRKUN | yes.NONM | yes.MRKS
        if not split.equals(yes.DIR):
            raise ValueError(
                f"{year}: direct purchase is not the sum of its parts for "
                f"{int(split.ne(yes.DIR).sum())} people."
            )
        answers = {
            name: yes[list(given)].any(axis=1).astype(float)
            for name, given in ANSWERS.items()
        }
        parts.append(pd.DataFrame(answers).set_axis(group.index))
    return pd.concat(parts).loc[persons.index, list(CALCULATED_COLUMNS)]


def main() -> None:
    spec = importlib.util.spec_from_file_location(_TOOL.stem, _TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--build-id", required=True)
    parser.add_argument(
        "--asec-source", type=tool._asec_source, action="append", required=True
    )
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    donors = load_meps_medical_spending_donors(fetch_meps_public_file())
    persons = tool.read_persons(args.dataset)
    sources = dict(args.asec_source)
    dataset_sha256 = tool._sha256(args.dataset)
    calculated, engine = read_calculated_coverage(
        args.coverage, persons.person_id, dataset_sha256
    )
    reported = reported_coverage(persons, sources)
    identity = persons.source_year.astype(str) + ":" + persons.PERIDNUM.astype(str)
    weight, columns = persons.weight, list(SPENDING_COLUMNS)

    def predictors(table: pd.DataFrame) -> pd.DataFrame:
        return person_medical_spending_predictors(persons, sources, table)

    matched = {REPORTED: predictors(reported), CALCULATED: predictors(calculated)}
    drawn = {
        name: impute_meps_medical_spending(rows, donors, identity)
        for name, rows in matched.items()
    }
    totals = drawn[REPORTED][columns].mul(weight, axis=0).sum() / 1e9
    if dataset_sha256 == MERGED_DATASET:
        np.testing.assert_allclose(totals, MERGED_TOTALS, atol=6e-5)

    labels = np.array([label for label, _start in AGE_GROUPS])
    band = labels[np.digitize(persons.A_AGE, [start for _, start in AGE_GROUPS[1:]])]
    shown = {
        name: tool.enough_respondents(rows, band).reindex(
            columns=[*labels, "all"], fill_value=False
        )
        for name, rows in drawn.items()
    }

    def by_age(spending: pd.DataFrame, name: str) -> pd.DataFrame:
        table = payer_age_table(spending, weight, persons.A_AGE)
        return table.where(shown[name])

    drawn_by_age = {name: by_age(rows, name) for name, rows in drawn.items()}
    mean_by_age = {
        name: by_age(expected_medical_spending(rows, donors), name)
        for name, rows in matched.items()
    }

    def medicaid_classes(rows: pd.DataFrame) -> dict[str, float]:
        """Millions with Medicaid, by whether private coverage is beside it."""

        code = rows.coverage.astype(int)
        medicaid, private = code.between(4, 7), code.isin([5, 7])
        return {
            "with_private": round(float(weight[medicaid & private].sum()) / 1e6, 2),
            "without_private": round(float(weight[medicaid & ~private].sum()) / 1e6, 2),
        }

    steps, table = {REPORTED: mean_by_age[REPORTED]["all"]}, reported.copy()
    medicaid_people = {REPORTED: medicaid_classes(matched[REPORTED])}
    for program, given in CALCULATED_COVERAGE.items():
        if program == "marketplace" and MARKETPLACE_COLUMN in calculated:
            given = (*given, MARKETPLACE_COLUMN)
        for name in given:
            table[name] = calculated[name].astype(float)
        rows = predictors(table)
        medicaid_people[f"+ {program}"] = medicaid_classes(rows)
        mean = expected_medical_spending(rows, donors)
        steps[f"+ {program}"] = by_age(mean, CALCULATED)["all"]

    paid = donors.meps_medicaid_paid_medical_spending
    groups = donors.coverage.astype(int)
    paid_per_person = (
        (paid * donors.weight)
        .groupby(groups)
        .sum()
        .div(donors.weight.groupby(groups).sum())
    )
    enough = paid.gt(0).groupby(groups).sum() >= MINIMUM_REPORTED_RESPONDENTS
    paid_per_person = paid_per_person[enough].rename(index=CLASSES)

    def people(rows: pd.DataFrame, weights: pd.Series, least: int = 0) -> pd.Series:
        groups = weights.groupby(rows.coverage)
        return (groups.sum() / 1e6).where(groups.size() >= least)

    by_class = pd.DataFrame(
        {
            "MEPS": people(donors, donors.weight, MINIMUM_REPORTED_RESPONDENTS),
            REPORTED: people(matched[REPORTED], weight),
            CALCULATED: people(matched[CALCULATED], weight),
        }
    ).reindex(list(CLASSES))
    for name in (REPORTED, CALCULATED):
        by_class[name] = by_class[name].fillna(0.0)
    moves = pd.crosstab(
        matched[REPORTED].coverage,
        matched[CALCULATED].coverage,
        weight / 1e6,
        aggfunc="sum",
    ).reindex(index=list(CLASSES), columns=list(CLASSES))
    moves = moves.fillna(0.0)

    def millions(mask: pd.Series) -> float:
        return round(float(weight[mask].sum()) / 1e6, 2)

    def has(frame: pd.DataFrame, program: str) -> pd.Series:
        return frame[list(CALCULATED_COVERAGE[program])].gt(0).any(axis=1)

    overlap = {
        program: {
            "both": millions(has(reported, program) & has(calculated, program)),
            "reported_only": millions(
                has(reported, program) & ~has(calculated, program)
            ),
            "calculated_only": millions(
                has(calculated, program) & ~has(reported, program)
            ),
        }
        for program in CALCULATED_COVERAGE
    }
    lost = has(reported, "medicaid") & ~has(calculated, "medicaid")
    lost_to = (
        weight[lost].groupby(matched[CALCULATED].coverage[lost]).sum() / 1e6
    ).rename(index=CLASSES)

    def records(frame: pd.DataFrame) -> dict:
        return json.loads(frame.round(4).to_json(orient="index"))

    receipt = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "microcosm_commit": tool._commit(),
        "build_id": args.build_id,
        "dataset_sha256": dataset_sha256,
        "calculated_coverage": engine,
        "drawn_by_age": {n: records(t) for n, t in drawn_by_age.items()},
        "mean_by_age": {n: records(t) for n, t in mean_by_age.items()},
        "mean_by_step": records(pd.DataFrame(steps)),
        "millions_with_medicaid_by_step": medicaid_people,
        "meps_medicaid_dollars_per_person_by_class": {
            name: round(float(value)) for name, value in paid_per_person.items()
        },
        "millions_by_class": records(by_class.rename(index=CLASSES)),
        "millions_by_class_reported_then_calculated": records(
            moves.rename(index=CLASSES, columns=CLASSES)
        ),
        "millions_by_program": overlap,
        "millions_reporting_medicaid_not_calculated_by_class": lost_to.round(
            3
        ).to_dict(),
    }

    def side_by_side(tables: dict[str, pd.DataFrame]) -> str:
        old, new = (tables[name].rename(index=tool.LABELS) for name in tables)

        def cell(before: float, after: float) -> str:
            if pd.isna(before) or pd.isna(after):
                return tool.TOO_FEW
            return f"{before:,.1f} → {after:,.1f} ({after - before:+,.1f})"

        ages = list(old.columns)
        lines = ["| | " + " | ".join(ages) + " |", "|---|" + "---:|" * len(ages)]
        for payer in old.index:
            cells = [cell(old.loc[payer, age], new.loc[payer, age]) for age in ages]
            lines.append(f"| {payer} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    wide = by_class.rename(index=CLASSES)
    wide.loc["All"] = [donors.weight.sum() / 1e6, *wide[[REPORTED, CALCULATED]].sum()]
    report = "\n\n".join(
        [
            f"Dataset build `{args.build_id}`; coverage calculated with policyengine-us "
            f"{engine['policyengine_us']}; microcosm "
            f"`{receipt['microcosm_commit'][:12]}`; run {receipt['generated']}.",
            "Each cell is the match on CPS answers → the match on calculated coverage "
            f'(change). "{tool.TOO_FEW.capitalize()}" marks a cell resting on fewer than '
            f"{MINIMUM_REPORTED_RESPONDENTS} MEPS respondents with a positive amount in "
            "either match.",
            "## Mean over donors, $ billions, 2024",
            side_by_side(mean_by_age),
            "## One draw, $ billions, 2024",
            side_by_side(drawn_by_age),
            "## Mean over donors as each program switches to the calculated value",
            tool.markdown(pd.DataFrame(steps).rename(index=tool.LABELS)),
            "## People by coverage, millions",
            tool.markdown(wide),
            "## Where people moved, millions: reported class (rows) to calculated",
            tool.markdown(moves.rename(index=CLASSES, columns=CLASSES), 2),
            "## People by program, millions",
            tool.markdown(pd.DataFrame(overlap).T, 2),
        ]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reported_coverage.json").write_text(
        json.dumps(receipt, indent=1) + "\n", encoding="utf-8"
    )
    (args.out / "reported_coverage.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

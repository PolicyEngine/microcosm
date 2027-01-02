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
from collections.abc import Callable, Iterator, Mapping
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
#: the answer at interview for a person born after the year. The state programs and the
#: members of a plan who are charged nothing have no CPS item of their own.
ANSWERS: dict[str, dict[str, str]] = {
    "medicaid_enrolled": {"CAID": "NOW_CAID"},
    "chip_enrolled": {"PCHIP": "NOW_PCHIP"},
    "basic_health_program_enrolled": {},
    "or_healthier_oregon_eligible": {},
    "medicare_enrolled": {"MCARE": "NOW_MCARE"},
    "person_receives_aca": {"MRKS": "NOW_MRKS"},
    "aca_enrollee_without_premium": {},
    "co_omnisalud_eligible": {},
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
) -> tuple[pd.DataFrame, pd.Series]:
    """The CPS answers, in the columns the engine's values come in, and who reports a
    full-price Marketplace plan. The match reads that answer by itself."""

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
        answers["full_price"] = yes.MRKUN
        parts.append(pd.DataFrame(answers).set_axis(group.index))
    table = pd.concat(parts).loc[persons.index]
    full_price = table.pop("full_price")
    return table[list(CALCULATED_COLUMNS)].assign(
        person_id=persons.person_id
    ), full_price


def switched(
    reported: pd.DataFrame, calculated: pd.DataFrame
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Switch one program at a time from the CPS answer to the calculated value, in the
    order of :data:`CALCULATED_COVERAGE`. Each step keeps the ones before it."""

    table = reported.copy()
    for program, given in CALCULATED_COVERAGE.items():
        if program == "marketplace" and MARKETPLACE_COLUMN in calculated:
            given = (*given, MARKETPLACE_COLUMN)
        for name in given:
            table[name] = calculated[name].astype(float)
        yield f"+ {program}", table.copy()


def held_programs(
    table: pd.DataFrame, rows: pd.DataFrame, full_price: pd.Series
) -> pd.DataFrame:
    """Who has each program, before the match makes a coverage class of it.

    ``table`` is what the match was given and ``rows`` the predictors it made of that.
    Full-price Marketplace plans count, and SSI counts from the age the match uses it.
    A child's Medicare counts here, though under 19 it sets no Medicare class.
    """

    held = pd.DataFrame(
        {
            program: table[list(given)].gt(0).any(axis=1)
            for program, given in CALCULATED_COVERAGE.items()
        }
    )
    if MARKETPLACE_COLUMN in table:
        full_price = table[MARKETPLACE_COLUMN].gt(0)
    held["marketplace"] |= full_price
    held["ssi"] = rows.ssi.eq(1)
    return held


def spending_by_age(
    enough_respondents: Callable[[pd.DataFrame, np.ndarray], pd.DataFrame],
    rows: pd.DataFrame,
    donors: pd.DataFrame,
    identity: pd.Series,
    weight: pd.Series,
    age: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One match: its draw, the draw by payer and age, and the mean over donors.

    Both tables hide a cell where this match's own draw rests on too few respondents.
    """

    labels = np.array([label for label, _start in AGE_GROUPS])
    band = labels[np.digitize(age, [start for _, start in AGE_GROUPS[1:]])]
    drawn = impute_meps_medical_spending(rows, donors, identity)
    shown = enough_respondents(drawn, band).reindex(
        columns=[*labels, "all"], fill_value=False
    )
    mean = expected_medical_spending(rows, donors)
    draw_table, mean_table = (
        payer_age_table(spending, weight, age).where(shown)
        for spending in (drawn, mean)
    )
    return drawn, draw_table, mean_table


def mean_at_each_step(
    reported: pd.DataFrame,
    calculated: pd.DataFrame,
    predictors: Callable[[pd.DataFrame], pd.DataFrame],
    mean_by_age: Callable[[pd.DataFrame], pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The mean for all ages as each program switches, and each step's predictors.

    ``mean_by_age`` hides the thin cells of the match it is given, so a step shows only
    what its own draw supports.
    """

    rows = {REPORTED: predictors(reported)}
    rows |= {step: predictors(table) for step, table in switched(reported, calculated)}
    means = {step: mean_by_age(given)["all"] for step, given in rows.items()}
    return pd.DataFrame(means), rows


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
    reported, full_price = reported_coverage(persons, sources)
    identity = persons.source_year.astype(str) + ":" + persons.PERIDNUM.astype(str)
    weight, columns = persons.weight, list(SPENDING_COLUMNS)

    def predictors(table: pd.DataFrame) -> pd.DataFrame:
        return person_medical_spending_predictors(persons, sources, table)

    def by_age(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return spending_by_age(
            tool.enough_respondents, rows, donors, identity, weight, persons.A_AGE
        )

    matched = {REPORTED: predictors(reported), CALCULATED: predictors(calculated)}
    results = {name: by_age(rows) for name, rows in matched.items()}
    drawn_by_age = {name: result[1] for name, result in results.items()}
    mean_by_age = {name: result[2] for name, result in results.items()}
    if dataset_sha256 == MERGED_DATASET:
        drawn = results[REPORTED][0][columns]
        totals = drawn.mul(weight, axis=0).sum() / 1e9
        np.testing.assert_allclose(totals, MERGED_TOTALS, atol=6e-5)

    def medicaid_classes(rows: pd.DataFrame) -> dict[str, float]:
        """Millions with Medicaid, by whether private coverage is beside it."""

        code = rows.coverage.astype(int)
        medicaid, private = code.between(4, 7), code.isin([5, 7])
        return {
            "with_private": round(float(weight[medicaid & private].sum()) / 1e6, 2),
            "without_private": round(float(weight[medicaid & ~private].sum()) / 1e6, 2),
        }

    steps, rows_by_step = mean_at_each_step(
        reported, calculated, predictors, lambda rows: by_age(rows)[2]
    )
    medicaid_people = {
        step: medicaid_classes(rows) for step, rows in rows_by_step.items()
    }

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

    had = held_programs(reported, matched[REPORTED], full_price)
    has = held_programs(calculated, matched[CALCULATED], full_price)
    overlap = {
        program: {
            "both": millions(had[program] & has[program]),
            "reported_only": millions(had[program] & ~has[program]),
            "calculated_only": millions(has[program] & ~had[program]),
        }
        for program in CALCULATED_COVERAGE
    }
    lost = had.medicaid & ~has.medicaid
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
        "mean_by_step": records(steps),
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
            "either match, or in the match at that step.",
            "## Mean over donors, $ billions, 2024",
            side_by_side(mean_by_age),
            "## One draw, $ billions, 2024",
            side_by_side(drawn_by_age),
            "## Mean over donors as each program switches to the calculated value",
            tool.markdown(steps.rename(index=tool.LABELS)),
            "## People by coverage, millions",
            tool.markdown(wide),
            "## Where people moved, millions: reported class (rows) to calculated",
            tool.markdown(moves.rename(index=CLASSES, columns=CLASSES), 2),
            "## People by program, millions",
            "Marketplace coverage includes full-price plans, and SSI counts from age 15. "
            "Medicare includes children, whom the match puts in no Medicare class.",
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

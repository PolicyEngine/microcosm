"""Read the pinned US donor, build families and price the wage distribution.

The donor columns come from New Zealand's own reader helpers: the same line
pointers, the same source-household identity and the same benefit-unit
builder. Only the columns this test needs are read. The cached arrays hold
donor records, so they stay outside the repository.

    python donor.py --donor <h5> --cache <folder outside the repository>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.tail_estimators import grouped_pareto_mle
from microcosm.frame.transport import (
    _donor_extras,
    _drop_two_person_parent_cycles,
    quantile_map,
)
from microcosm.frame.unit_construction import (
    BenefitUnitRule,
    DependentChildRule,
    build_benefit_units,
    reciprocal_partner_rows,
)

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "outputs" / "plan.json"

PERSON_COLUMNS = [
    "person_id",
    "person_household_id",
    "A_LINENO",
    "A_SPOUSE",
    "PECOHAB",
    "PEPAR1",
    "PEPAR2",
    "is_household_head",
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
    "source_year",
    "source_household_id",
    "person_source_id",
    "person_support_channel",
    "age",
    "is_female",
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
    "farm_operations_income",
]

#: A family is an adult, a co-resident partner and their children under 18.
FAMILY_RULE = BenefitUnitRule(
    entity="family",
    dependent_child=DependentChildRule(max_age=17, financial_independence=None),
    unparented_child="reference_person_unit",
    split_parents="first_parent_unit",
    provenance={
        "child": "Child allowance counts children under 18 (National Insurance "
        "Institute, table 6.2.1).",
        "placement": "New Zealand's placement for a child with no parent at home.",
    },
)


def load_plan() -> dict:
    return json.loads(PLAN.read_text())


def read_donor(path: Path, chunk: int = 60_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    with pd.HDFStore(path, mode="r") as store:
        rows = store.get_storer("person").nrows
        person = pd.concat(
            [
                store.select("person", start=at, stop=min(at + chunk, rows))[
                    PERSON_COLUMNS
                ]
                for at in range(0, rows, chunk)
            ],
            ignore_index=True,
        )
        household = store["household"][
            ["household_id", "household_support_channel", "household_weight"]
        ]
    return person, household


def build_cache(donor: Path, cache: Path) -> dict:
    plan = load_plan()
    if donor.stat().st_size != plan["donor"]["size_bytes"]:
        raise SystemExit("The donor's size differs from New Zealand's pin.")
    with donor.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != plan["donor"]["sha256"]:
        raise SystemExit("The donor's SHA-256 differs from New Zealand's pin.")
    person, household = read_donor(donor)
    staged = _donor_extras(person, household)
    concept = pd.DataFrame(
        {
            "person_id": person["person_id"],
            "person_household_id": person["person_household_id"],
            "age": person["age"].astype(int),
            **staged["pointers"],
        }
    )
    dropped = _drop_two_person_parent_cycles(concept)
    homes = pd.DataFrame(
        {
            "household_id": household["household_id"],
            "reference_person_id": staged["reference_person_id"],
        }
    )
    units, membership = build_benefit_units(concept, homes, FAMILY_RULE)
    unit = pd.Index(units["family_id"]).get_indexer(membership)
    person_index = pd.Index(concept["person_id"])
    child = (concept["age"].to_numpy(float) < 18) & (
        membership.to_numpy() != concept["person_id"].to_numpy()
    )
    partner = reciprocal_partner_rows(concept, homes)
    # The head's partner sits in the head's family; no other partner pair can.
    head = person_index.get_indexer(units["family_head_person_id"])
    child &= partner < 0
    couple = partner[head] >= 0
    children = np.bincount(unit[child], minlength=len(units))
    named = np.zeros(len(concept), dtype=bool)
    for column in ("parent_1_person_id", "parent_2_person_id"):
        present = concept[column].notna().to_numpy()
        named[person_index.get_indexer(concept[column][present].to_numpy(np.int64))] = (
            True
        )
    child_at_home = named[head] | np.where(couple, named[partner[head]], False)
    home = pd.Index(household["household_id"])
    source, _ = pd.factorize(staged["source_household_ids"], sort=False)
    arrays = {
        "hh_source": source,
        "hh_clone": (staged["support_strata"] == "us:puf_tax_detail"),
        "hh_design_us": staged["weights"],
        "p_hh": home.get_indexer(person["person_household_id"]),
        "p_unit": unit,
        "p_child": child,
        "p_age": person["age"].to_numpy(float),
        "p_female": person["is_female"].to_numpy(bool),
        "p_wage_usd": person["employment_income_before_lsr"].to_numpy(float),
        "p_self_usd": person[
            [
                "self_employment_income_before_lsr",
                "sstb_self_employment_income_before_lsr",
                "farm_operations_income",
            ]
        ]
        .to_numpy(float)
        .sum(axis=1),
        "p_year": person["source_year"].to_numpy(int),
        "u_hh": home.get_indexer(units["family_household_id"]),
        "u_children": children,
        "u_couple": couple,
        "u_child_at_home": child_at_home,
    }
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cache / "donor.npz", **arrays)
    receipt = {
        "donor_sha256": digest,
        "households": len(household),
        "people": len(person),
        "families": len(units),
        "source_households": int(source.max() + 1),
        "parent_cycle_edges_dropped": dropped,
        "people_by_source_year": {
            str(year): int(count)
            for year, count in zip(
                *np.unique(arrays["p_year"], return_counts=True), strict=True
            )
        },
        "people_with_a_cohabiting_partner_line_by_source_year": {
            str(year): int(
                (person["PECOHAB"].to_numpy(float)[arrays["p_year"] == year] > 0).sum()
            )
            for year in np.unique(arrays["p_year"])
        },
        "family_rule": FAMILY_RULE.to_dict(),
    }
    (cache / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def load_cache(
    cache: Path, share: float = 1.0, seed: int = 20261223
) -> dict[str, np.ndarray]:
    """The cached arrays, or those of a random share of source households."""

    with np.load(cache / "donor.npz") as stored:
        data = {name: stored[name] for name in stored.files}
    if share >= 1:
        return data
    count = int(data["hh_source"].max()) + 1
    picked = np.random.default_rng(seed).random(count) < share
    return subset(data, picked)


def average_wage(plan: dict) -> float:
    """The average monthly wage that cuts the survey's bands."""

    return next(
        row["upper"] / 12
        for row in plan["wage_bands_nis_a_year"]
        if row["band"] == "75pct-to-100pct-avg"
    )


def subset(data: dict[str, np.ndarray], picked: np.ndarray) -> dict[str, np.ndarray]:
    """Keep the source households ``picked`` marks, with all their copies."""

    keep_hh = picked[data["hh_source"]]
    keep_p, keep_u = keep_hh[data["p_hh"]], keep_hh[data["u_hh"]]
    hh_row, unit_row = np.cumsum(keep_hh) - 1, np.cumsum(keep_u) - 1
    keep = {"h": keep_hh, "p": keep_p, "u": keep_u}
    out = {name: values[keep[name[0]]] for name, values in data.items()}
    out["hh_source"] = pd.factorize(out["hh_source"])[0]
    out["p_hh"], out["u_hh"] = hh_row[out["p_hh"]], hh_row[out["u_hh"]]
    out["p_unit"] = unit_row[out["p_unit"]]
    return out


def thin(
    data: dict[str, np.ndarray], plan: dict, rule: dict
) -> tuple[dict[str, np.ndarray], dict]:
    """Keep every large family and a random share of smaller ones.

    The class of a source household is its largest family's child count. The
    share kept makes the fitted totals need about the same weight in each
    class, given the start weight at which the 6+ cell needs ``rule``'s ratio.
    """

    value = {row["id"]: row["value"] for row in plan["totals"] if row["role"] == "fit"}
    labels = ("0", "1", "2", "3", "4", "5", "6+")
    published = {name: value.get(f"families.children.{name}") for name in labels}
    homes = sum(v for name, v in value.items() if name.startswith("households.size."))
    published["0"] = homes - sum(v for v in published.values() if v)
    largest = np.zeros(int(data["hh_source"].max()) + 1, dtype=int)
    np.maximum.at(largest, data["hh_source"][data["u_hh"]], data["u_children"])
    largest = np.minimum(largest, 6)
    counts = np.bincount(largest, minlength=7)
    start = published["6+"] / counts[6] / rule["start_ratio_of_6_plus"]
    rates = [
        min(1.0, published[name] / (counts[at] * start))
        for at, name in enumerate(labels)
    ]
    draw = np.random.default_rng(rule["seed"]).random(len(largest))
    picked = draw < np.asarray(rates)[largest]
    return subset(data, picked), {
        "source_households_before": int(len(largest)),
        "source_households_kept": int(picked.sum()),
        "share_kept_by_children": dict(
            zip(labels, [round(r, 4) for r in rates], strict=True)
        ),
        "kept_by_children": dict(
            zip(labels, np.bincount(largest[picked], minlength=7).tolist(), strict=True)
        ),
    }


def design_weights(data: dict[str, np.ndarray], people: float) -> np.ndarray:
    """New Zealand's start: one equal weight per source household.

    Copies of a source household share its weight. The whole file is scaled to
    the destination's population.
    """

    source = data["hh_source"]
    weight = 1.0 / np.bincount(source)[source]
    return weight * people / weight[data["p_hh"]].sum()


def map_wages(
    data: dict[str, np.ndarray], weights: np.ndarray, plan: dict
) -> tuple[np.ndarray, dict]:
    """Give each wage earner aged 17+ the Israeli wage at the same rank."""

    rows = plan["wage_bands_nis_a_year"]
    total = sum(row["share_percent"] for row in rows)
    shares = [row["share_percent"] / total for row in rows]
    shares[-1] = 1.0 - sum(shares[:-1])
    bands = [
        {"lower": row["lower"], "upper": row["upper"], "share": share}
        for row, share in zip(rows, shares, strict=True)
    ]
    fit = grouped_pareto_mle(
        [
            (row["band"], row["lower"], row["upper"], row["share_percent"])
            for row in rows[-3:]
        ],
        bracket=(Fraction("1.00000095367431640625"), Fraction(64)),
        iterations=64,
    )
    earner = (data["p_wage_usd"] > 0) & (data["p_age"] >= 17)
    wage = np.zeros(len(earner))
    wage[earner] = quantile_map(
        data["p_wage_usd"][earner],
        weights[data["p_hh"]][earner],
        bands,
        interpolation={"method": "pareto", "alpha": fit.alpha_float},
    )
    return wage, {
        "pareto_alpha": fit.alpha_float,
        "anchor_bands": [row["band"] for row in rows[-3:]],
        "mean_nis_a_month": float(
            np.average(wage[earner], weights=weights[data["p_hh"]][earner]) / 12
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if HERE.parents[3] in args.cache.resolve().parents:
        raise SystemExit("The cache holds donor records: put it outside the repo.")
    print(json.dumps(build_cache(args.donor, args.cache), indent=1))


if __name__ == "__main__":
    main()

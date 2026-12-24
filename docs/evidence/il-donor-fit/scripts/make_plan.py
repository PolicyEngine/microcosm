"""Write the test plan: published totals, held-out cells, thresholds and settings.

Run this before any fit. It reads the two files of extracted published figures
and New Zealand's declarations, and writes ``outputs/plan.json``. Each total
keeps its source link, location and file hash.

    python make_plan.py --notes <folder with the two JSON files>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NZ = ROOT / "packages/microcosm-build/src/microcosm/build/nz"
YEAR = "2024"

AGE_BANDS = [f"{a}-{a + 4}" for a in range(0, 85, 5)] + ["85+"]
SEXES = {"male": "men", "female": "women"}

#: Chosen on 23 December 2026, before the donor's support was measured and
#: before any fit. No cell below enters a fit.
HELD_OUT_AGE_SEX = {
    ("male", "10-14"),
    ("female", "30-34"),
    ("male", "45-49"),
    ("female", "65-69"),
    ("male", "80-84"),
}
HELD_OUT_WAGE = {("men", "75pct-to-100pct-avg"), ("women", "2-to-3x-avg")}

#: The seven bands of survey 326, table 42, as multiples of the average wage.
#: ``None`` is the minimum wage or no limit.
WAGE_BANDS = [
    ("up-to-min-wage", 0, "minimum"),
    ("min-wage-to-75pct-avg", "minimum", 0.75),
    ("75pct-to-100pct-avg", 0.75, 1),
    ("1-to-2x-avg", 1, 2),
    ("2-to-3x-avg", 2, 3),
    ("3-to-4x-avg", 3, 4),
    ("over-4x-avg", 4, None),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Book:
    """Published records by id, each with its source."""

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text())
        self.records = {row["id"]: row for row in data["records"]}
        sources = data["sources"]
        self.sources = (
            sources
            if isinstance(sources, dict)
            else {row["id"]: row for row in sources}
        )

    def source(self, record: dict) -> dict:
        key = record.get("source_id") or record["source"]
        while key not in self.sources and "-" in key:
            key = key.rsplit("-", 1)[0]
        found = self.sources[key]
        return {
            "record": record["id"],
            "publisher": found.get("publisher"),
            "title": found.get("title"),
            "url": record.get("url") or found.get("url"),
            "location": record.get("locator") or record.get("location"),
            "file_sha256": record.get("sha256") or found.get("sha256"),
            "retrieved": found.get("retrieved") or found.get("retrieved_on"),
            "printed_value": record["value"],
            "printed_unit": record["unit"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes", type=Path, required=True)
    args = parser.parse_args()
    demo = Book(args.notes / "demographic-totals.json")
    income = Book(args.notes / "income-totals.json")
    bands = json.loads((args.notes / "income-totals.json").read_text())[
        "band_thresholds"
    ]
    rows: list[dict] = []

    def add(key, family, role, value, unit, records, book, derivation=None) -> None:
        rows.append(
            {
                "id": key,
                "family": family,
                "role": role,
                "value": value,
                "unit": unit,
                "period": YEAR,
                "derivation": derivation or "as printed, in single units",
                "sources": [book.source(book.records[name]) for name in records],
            }
        )

    # People by age and sex: Israelis, yearly average.
    for sex in SEXES:
        for band in AGE_BANDS:
            parts = ["85-89", "90-94", "95+"] if band == "85+" else [band]
            names = [f"pop_age.{YEAR}.total.{sex}.{part}" for part in parts]
            value = 1000 * sum(demo.records[name]["value"] for name in names)
            held = (sex, band) in HELD_OUT_AGE_SEX
            add(
                f"people.{SEXES[sex]}.{band}",
                "people_age_sex",
                "held_out" if held else "fit",
                round(value),
                "people",
                names,
                demo,
                "sum of the printed bands 85-89, 90-94 and 95+"
                if band == "85+"
                else None,
            )

    # Households by size. CBS's survey households hold fewer people than its
    # population table, so the count is raised to the full population.
    total = demo.records[f"hh.{YEAR}.total.count"]["value"]
    mean = demo.records[f"hh.{YEAR}.total.mean_size"]["value"]
    people = demo.records[f"pop.{YEAR}.avg.israelis_total"]["value"]
    coverage = people / (total * mean)
    for size in ("1", "2", "3", "4", "5", "6", "7+"):
        name = f"hh_size.{YEAR}.total.pct.{size}"
        add(
            f"households.size.{size}",
            "households_size",
            "fit",
            round(1000 * total * demo.records[name]["value"] / 100 * coverage),
            "households",
            [name, f"hh.{YEAR}.total.count"],
            demo,
            "printed share times printed total, times the coverage factor",
        )

    # Families with children under 18, National Insurance counts.
    for count in ("1", "2", "3", "4", "5", "6+"):
        names = [
            f"nii_child.{YEAR}.families.{part}"
            for part in (["6", "7+"] if count == "6+" else [count])
        ]
        add(
            f"families.children.{count}",
            "families_children",
            "fit",
            sum(demo.records[name]["value"] for name in names),
            "families",
            names,
            demo,
            "sum of the printed counts for 6 and 7+" if count == "6+" else None,
        )
    for count in ("6", "7+"):
        name = f"nii_child.{YEAR}.families.{count}"
        add(
            f"families.children.{count}",
            "families_children",
            "held_out",
            demo.records[name]["value"],
            "families",
            [name],
            demo,
        )
    name = f"nii_child.{YEAR}.children.all"
    add(
        "families.children_total",
        "families_children",
        "held_out",
        demo.records[name]["value"],
        "children",
        [name],
        demo,
    )
    # Family type, CBS survey families, raised by the same coverage factor.
    for key, name in (
        ("lone_parent_youngest_0_17", "lone_parent_youngest_0_17"),
        ("couple_youngest_0_17", "couple_youngest_0_17"),
        ("couple_no_children", "couple_no_children"),
    ):
        record = f"fam_type.{YEAR}.total.{name}"
        add(
            f"families.type.{key}",
            "families_type",
            "held_out",
            round(1000 * demo.records[record]["value"] * coverage),
            "families",
            [record],
            demo,
            "printed count times the coverage factor",
        )

    # Employees aged 17+ by sex and yearly wage divided by 12, survey 326.
    for sex in ("men", "women"):
        count_name = f"nii-employees-wage-count-{sex}-{YEAR}"
        count = income.records[count_name]["value"]
        names = {
            band: f"nii-employees-wage-share-month-in-year-{band}-{sex}-{YEAR}"
            for band, _, _ in WAGE_BANDS
        }
        printed = sum(income.records[name]["value"] for name in names.values())
        for band, name in names.items():
            held = (sex, band) in HELD_OUT_WAGE
            add(
                f"employees.{sex}.{band}",
                "employees_wage_band",
                "held_out" if held else "fit",
                round(count * income.records[name]["value"] / printed),
                "employees",
                [name, count_name],
                income,
                f"printed share over the sum of printed shares ({printed:.1f}), "
                "times the printed count",
            )
        mean_name = f"nii-employees-wage-mean-month-in-year-{sex}-{YEAR}"
        add(
            f"wages.{sex}",
            "wage_total",
            "fit",
            count * income.records[mean_name]["value"] * 12,
            "NIS a year",
            [mean_name, count_name],
            income,
            "printed mean times printed count times 12",
        )
    for sex in ("total", "men", "women"):
        name = f"nii-employees-wage-median-month-in-year-{sex}-{YEAR}"
        add(
            f"median_wage.{sex}",
            "median_wage",
            "held_out",
            income.records[name]["value"],
            "NIS a month in the year",
            [name],
            income,
        )
    for key, name in (
        ("self_employed", f"nii-self-emp-own-count-total-{YEAR}"),
        ("all_workers", f"nii-all-workers-count-total-{YEAR}"),
    ):
        add(
            f"workers.{key}",
            "workers",
            "held_out",
            income.records[name]["value"],
            "people",
            [name],
            income,
        )

    minimum = {row["period"]: row["value"] for row in bands["minimum_wage_monthly"]}
    first, later = minimum["from April 2023"], minimum["from April 2024"]
    average = {row["year"]: row["value"] for row in bands["average_wage_per_job"]}[
        int(YEAR)
    ]
    cut = (3 * first + 9 * later) / 12

    def edge(value):
        if value is None:
            return None
        return 12 * (cut if value == "minimum" else value * average)

    national = [
        income.records[f"nii-employees-wage-share-month-in-year-{band}-total-{YEAR}"][
            "value"
        ]
        for band, _, _ in WAGE_BANDS
    ]
    settings = json.loads((NZ / "calibration_settings.json").read_text())
    checks = {
        row["id"]: row for row in json.loads((NZ / "checks.json").read_text())["checks"]
    }
    donor = json.loads((NZ / "transport_inputs.json").read_text())["donor"]
    plan = {
        "written": "2026-12-23",
        "purpose": "Test whether New Zealand's US donor can be reweighted to "
        "Israeli population, family and wage totals. Not a country build.",
        "reference_year": YEAR,
        "reference_year_reason": "2024 is the latest year with published figures "
        "for every fitted family of totals, wages by band and sex included. The "
        "donor's money is also declared as calendar 2024. No figure is moved "
        "between years, so no growth factor is used.",
        "coverage_factor": {
            "value": coverage,
            "formula": "Israelis / (households x mean household size)",
            "inputs_thousands": [people, total, mean],
            "status": "our assumption: people outside the survey's households "
            "live in households of the same size mix",
        },
        "wage_bands_nis_a_year": [
            {
                "band": band,
                "lower": edge(low),
                "upper": edge(high),
                "share_percent": share,
            }
            for (band, low, high), share in zip(WAGE_BANDS, national, strict=True)
        ],
        "wage_band_note": "The survey cuts bands at an average wage of "
        f"{average} NIS a month. It doesn't print its yearly minimum-wage cut. "
        f"We use the month-weighted 2024 mean, {cut:.2f} NIS "
        f"({first} for 3 months and {later} for 9). That is our assumption.",
        "donor": {
            "sha256": donor["sha256"],
            "size_bytes": donor["size_bytes"],
            "revision": donor["revision"],
            "locator": donor["locator"],
        },
        "nz_settings": {
            key: settings[key]
            for key in (
                "epochs",
                "learning_rate",
                "mass",
                "max_weight_ratio",
                "weight_anchor",
                "l2_lambda",
                "l2_basis",
            )
        },
        "thresholds": {
            "source_household_ess_min": checks["weight_effective_sample_size"][
                "parameters"
            ]["minimum_effective_sample_size"],
            "max_over_positive_median_max": checks["weight_max_to_median_ratio"][
                "parameters"
            ]["maximum_max_to_median_ratio"],
            "fitted_total_within": checks["calibration_per_family_fit"]["parameters"][
                "within"
            ],
            "demography_within_nz": checks["demography_per_family_fit"]["parameters"][
                "within"
            ],
            "cell_ess_min": checks["reported_cell_support"]["parameters"][
                "minimum_cell_ess"
            ],
            "cell_single_donor_share_max": checks["reported_cell_support"][
                "parameters"
            ]["maximum_single_donor_dollar_share"],
            "source": "packages/microcosm-build/src/microcosm/build/nz/checks.json",
        },
        "input_sha256": {
            "demographic-totals.json": sha256(args.notes / "demographic-totals.json"),
            "income-totals.json": sha256(args.notes / "income-totals.json"),
            "nz/calibration_settings.json": sha256(NZ / "calibration_settings.json"),
            "nz/checks.json": sha256(NZ / "checks.json"),
        },
        "totals": rows,
    }
    out = HERE.parent / "outputs" / "plan.json"
    out.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
    roles = [row["role"] for row in rows]
    print(out, roles.count("fit"), "fitted,", roles.count("held_out"), "held out")


if __name__ == "__main__":
    main()

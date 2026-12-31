"""National CPS ASEC child counts by SPM unit size and annual wages."""

import hashlib
import json
from importlib.resources import files

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.education_assistance_source import (
    ASEC_EDUCATION_ASSISTANCE_ARCHIVES,
)
from microcosm.calibrate import (
    CalibrationHierarchy,
    HierarchyCategory,
    HierarchyGeography,
    HierarchyNode,
    TargetSpec,
)

FAMILY = "cps_large_family_children"
BANDS = ["under_30000", "30000_to_75000_inclusive", "over_75000"]
DEFINITION = (
    "CPS ASEC public person file, A_AGE < 18, at least four such persons per "
    "SPM_ID, all-member WSAL_VAL, MARSUPWT / 100"
)
ASSET = files("microcosm.build.us").joinpath("large_family_children.json")


def provenance(pin):
    return {
        "archive": pin.zip_url.split("/")[-1],
        "sha256": pin.zip_sha256,
        "member": pin.member,
        "member_sha256": pin.member_sha256,
        "rows": pin.rows,
    }


def averages(surveys):
    return [
        round(sum(column) / len(surveys))
        for column in zip(*(s["counts"] for s in surveys.values()), strict=True)
    ]


def reviewed_counts():
    raw = ASSET.read_bytes()
    data = json.loads(raw)
    surveys = data["surveys"]
    if (
        data["definition"] != DEFINITION
        or data["bands"] != BANDS
        or set(surveys) != {"2024", "2025", "2026"}
    ):
        raise ValueError("Unexpected CPS large family definition or survey years")
    for year, survey in surveys.items():
        pin = ASEC_EDUCATION_ASSISTANCE_ARCHIVES[int(year) - 1]
        if any(survey[k] != v for k, v in provenance(pin).items()):
            raise ValueError(f"Wrong CPS source for {year}")
        if len(survey["counts"]) != 3 or any(
            type(n) is not int or n < 0 for n in survey["counts"]
        ):
            raise ValueError(f"Invalid CPS counts for {year}")
    if data["average"] != averages(surveys):
        raise ValueError("CPS large family average disagrees with annual counts")
    return data, hashlib.sha256(raw).hexdigest()


def large_family_specs(period):
    if str(period) != "2024":
        raise ValueError("Large family targets support only 2024")
    data, digest = reviewed_counts()
    return tuple(
        TargetSpec(
            name=f"{FAMILY}.{band}",
            measure=f"{FAMILY}.{band}",
            family=FAMILY,
            entity="household",
            source="Microcosm tabulation of Census CPS ASEC public person files 2024-2026",
            period=period,
            value=count,
            hierarchy=CalibrationHierarchy(
                provider=HierarchyNode("cps_asec", "Census CPS ASEC"),
                category=HierarchyCategory(
                    FAMILY,
                    "Children in SPM units with four or more children",
                    "cps_asec",
                ),
                geography=HierarchyGeography("0100000US", "United States", "country"),
                dimensions=(),
                target=HierarchyNode(f"{FAMILY}.{band}", band.replace("_", " ")),
            ),
            metadata={
                "materializer": FAMILY,
                "target_role": FAMILY,
                "geography_level": "country",
                "geography_scope": "country",
                "source_measure_id": "population",
                "measure_mode": "indicator_sum",
                "source_period": "2024",
                "target_period": "2024",
                "wage_band": band,
                "definition": DEFINITION,
                "asset_sha256": digest,
                "surveys": json.dumps(data["surveys"], sort_keys=True),
            },
        )
        for band, count in zip(BANDS, data["average"], strict=True)
    )


def child_bands(home, unit, age, wages):
    """One mask per band, retaining person rows for the ASEC person weights."""
    if (
        unit.isna().any()
        or home.isna().any()
        or home.groupby(unit).nunique().gt(1).any()
    ):
        raise ValueError("Missing family or household ID or family in two homes")
    if not np.isfinite(wages).all() or (wages < 0).any():
        raise ValueError("Missing or negative wage")
    child = age < 18
    eligible = child & (child.groupby(unit).transform("sum") >= 4)
    total = wages.groupby(unit).transform("sum")
    return {
        BANDS[0]: eligible & (total < 30_000),
        BANDS[1]: eligible & total.between(30_000, 75_000),
        BANDS[2]: eligible & (total > 75_000),
    }


def household_counts(frame):
    person = frame.table("person")
    home = person["person_household_id"]
    if person[["age", "employment_income_before_lsr"]].isna().any(axis=None):
        raise ValueError("Missing age or wage")
    masks = child_bands(
        home,
        person["person_spm_unit_id"],
        person["age"],
        person["employment_income_before_lsr"].astype(float),
    )
    # Collapse only after assigning bands, including every unit in the home.
    return (
        pd.DataFrame({**masks, "children": person["age"] < 18})
        .groupby(home)
        .sum()
        .reindex(frame.table("household")["household_id"], fill_value=0)
    )


def build_summary(frame, registry, weights):
    """One line for the finished build. It never stops one: with the rows
    fitted, the same faults stop the build when their columns are made."""
    try:
        counts = household_counts(frame)
    except (KeyError, ValueError) as exc:
        return f"Children in SPM units with 4+ children: not counted ({exc})"
    totals = counts.T @ frame.weights_for("household").values
    survey, _ = reviewed_counts()
    share = totals[BANDS].sum() / totals.children if totals.children else 0
    loss = sum(
        weight
        for spec, weight in zip(registry.specs, weights, strict=True)
        if spec.family == FAMILY
    )
    cells = ", ".join(
        f"{band} {totals[band]:.0f}/{count}"
        for band, count in zip(BANDS, survey["average"], strict=True)
    )
    return (
        f"Children in SPM units with 4+ children: {share:.2%} "
        f"(build/CPS ASEC: {cells}), loss weight {loss / sum(weights):.6%}"
    )

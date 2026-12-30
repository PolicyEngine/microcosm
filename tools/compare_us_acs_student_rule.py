"""Compare ACS tax units at survey weights, retaining only aggregate outputs."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from microcosm.build.us_runtime.acs_pums import AcsPumsSource, build_acs_pums_unit_frame


def _totals(weights):
    return {"records": len(weights), "weighted": float(weights.sum())}


def _snapshot(source, enabled):
    frame, _ = build_acs_pums_unit_frame(source, student_rule=enabled)
    rows = frame.table("person")
    homes = frame.table("household").set_index("household_id")
    household = rows["person_household_id"]
    state = household.map(homes["ST"])
    weights = pd.Series(frame.weights_for("household").values, index=homes.index)
    dependent = rows["tax_unit_role_input"].eq("DEPENDENT")
    head = rows["tax_unit_role_input"].eq("HEAD")
    units = rows["person_tax_unit_id"]
    age = rows["A_AGE"]
    bands = pd.cut(
        age,
        [-1, 16, 18, 19, 20, 21, 22, 23, float("inf")],
        labels=["under 17", "17-18", "19", "20", "21", "22", "23", "24+"],
    )
    people = rows["PWGTP"].where(dependent)
    unit_weight = household[head].map(weights)
    status = frame.table("tax_unit").set_index("tax_unit_id")["filing_status_input"]
    children = dependent.groupby(units).sum()
    report = {"tax units": _totals(unit_weight)}
    for band, group in people.groupby(bands, observed=False):
        report[f"dependents {band}"] = _totals(group.dropna())
    for (filing, count), group in unit_weight.groupby(
        [units[head].map(status), units[head].map(children)]
    ):
        report[f"units {filing}, {count} dependents"] = _totals(group)
    young = people.where(age.between(19, 23))
    for code, group in young.groupby(state):
        report[f"{code} dependents 19-23"] = _totals(group.dropna())
    for code, group in unit_weight.groupby(state[head]):
        report[f"{code} tax units"] = _totals(group)

    # Keep only the survey keys and masks across the two loader calls.
    keys = pd.MultiIndex.from_arrays(
        [household.map(homes["SERIALNO"]), rows["SPORDER"]]
    )
    masks = pd.DataFrame(index=keys)
    masks["dependent"] = dependent.to_numpy()
    if not enabled:
        masks["alone"] = (~units.duplicated(keep=False)).to_numpy()
        masks["protected"] = (
            age.ge(24)
            | (age.between(19, 23) & ~pd.to_numeric(rows["SCHG"]).between(11, 16))
        ).to_numpy()
    return report, masks


def compare(source):
    before, old = _snapshot(source, False)
    after, new = _snapshot(source, True)
    if len(old) != len(new) or not old.index.isin(new.index).all():
        raise ValueError("Survey person keys changed")
    claimed = new["dependent"].reindex(old.index)
    lost = before["tax units"]["records"] - after["tax units"]["records"]
    if lost != int((claimed & ~old.dependent & old.alone).sum()):
        raise ValueError("Unit reduction does not reconcile with new singleton claims")
    if (
        version("microunit") == "0.1.0"
        and ((claimed != old.dependent) & old.protected).any()
    ):
        raise ValueError("Dependency changed outside the student age or school range")
    zero = {"records": 0, "weighted": 0.0}
    return {
        key: {"before": before.get(key, zero), "after": after.get(key, zero)}
        for key in dict.fromkeys([*before, *after])
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("household_zip", type=Path)
    parser.add_argument("person_zip", type=Path)
    parser.add_argument("--max-households", type=int)
    parser.add_argument("--output", type=Path, required=True, help="Output file stem")
    args = parser.parse_args(argv)
    if (
        args.output.with_suffix(".json").exists()
        or args.output.with_suffix(".txt").exists()
    ):
        parser.error("Choose a new output stem")
    try:
        report = compare(
            AcsPumsSource(
                args.household_zip, args.person_zip, max_households=args.max_households
            )
        )
    except (ValueError, KeyError) as exc:
        # Archive errors can include example survey identifiers.
        parser.error(f"ACS comparison failed ({type(exc).__name__})")
    lines = [f"{'Weighted count':48} {'Before':>14} {'After':>14} {'Change':>14}"]
    for label, values in report.items():
        old, new = (values[key]["weighted"] for key in ("before", "after"))
        lines.append(f"{label:48} {old:14,.0f} {new:14,.0f} {new - old:+14,.0f}")
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    args.output.with_suffix(".txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

"""Compare 2024 ACS tax units at survey weights using local PUMS archives.

Run with --household-zip, --person-zip and --output-dir. The JSON includes
state breakdowns. The text table shows national totals. Both runs use the
same parent identities (those known with links enabled) for attribution.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_pums import AcsPumsSource, build_acs_pums_unit_frame


def _snapshot(source, *, family_links):
    """Retain only comparison fields so the full frame dies before the next build."""
    side = {}
    frame, _ = build_acs_pums_unit_frame(
        source, family_links=family_links, family_link_tables=side
    )
    people = frame.table("person")
    homes = frame.table("household").set_index("household_id")
    home = people["person_household_id"]
    units = frame.table("tax_unit").set_index("tax_unit_id")
    tax = people["person_tax_unit_id"]
    role = people["tax_unit_role_input"]
    line = people["SPORDER"]
    # Dense unit IDs can shift everywhere when a single pair starts filing
    # together. Compare household-local head and spouse lines instead.
    rows = pd.DataFrame(
        {
            "SERIALNO": home.map(homes["SERIALNO"]),
            "SPORDER": line,
            "unit": tax,
            "head": line.where(role == "HEAD", 0).groupby(tax).transform("max"),
            "spouse": line.where(role == "SPOUSE", 0).groupby(tax).transform("max"),
            "status": tax.map(units["filing_status_input"]).astype("category"),
            "role": role.astype("category"),
            "related": people["is_related_to_head_or_spouse"],
            "size": tax.groupby(tax).transform("size"),
        }
    )
    if family_links:
        rows["linked"] = people["source_row_id"].isin(side["members"].index)
        rows["state"] = home.map(homes["ST"]).astype("category")
        weights = pd.Series(frame.weights_for("household").values, index=homes.index)
        rows["weight"] = home.map(weights)
        for field in ("AGEP", "RELSHIPP", "PEPAR1", "PEPAR2", "A_SPOUSE", "PWGTP"):
            rows[field] = people[field].to_numpy(copy=True)
    return rows.set_index(["SERIALNO", "SPORDER"])


def _check_scope(before, after):
    linked = after["linked"]
    affected = linked.groupby(before["unit"]).transform("any") | linked.groupby(
        after["unit"]
    ).transform("any")
    for field in ("head", "spouse", "role", "status", "related", "size"):
        changed = before[field].astype(object) != after[field].astype(object)
        if (changed & ~affected).any():
            raise ValueError(f"Tax unit {field} changed outside affected units")


def _totals(rows, fields, weight):
    def counts(keys):
        return (
            rows.groupby(keys, observed=True)[weight]
            .agg(records="size", weighted="sum")
            .reset_index()
            .to_dict("records")
        )

    return {"national": counts(fields), "by_state": counts(["state", *fields])}


def _summarize(units, facts):
    dependent = units["role"] == "DEPENDENT"
    minor = facts["AGEP"] < 19
    children = facts.loc[minor, ["state", "PWGTP"]].copy()
    children["age"] = np.where(facts.loc[minor, "AGEP"] < 15, "under_15", "15_to_18")
    own = pd.Series(False, index=children.index)
    for parent in ("PEPAR1", "PEPAR2"):
        line = facts.loc[minor, parent]
        own |= (line > 0) & (
            (line == units.loc[minor, "head"]) | (line == units.loc[minor, "spouse"])
        )
    reference = (
        (facts["RELSHIPP"].isin([20, 21, 23]) & ~dependent)
        .groupby(units["unit"])
        .transform("any")
    )
    children["claimant"] = np.select(
        [~dependent[minor], own, reference[minor]],
        ["own_unit", "own_parent", "reference_or_spouse"],
        default="other",
    )

    heads = units["role"] == "HEAD"
    filers = facts.loc[heads, ["state", "weight"]].copy()
    filers["status"] = units.loc[heads, "status"]
    filers["children"] = (
        (minor & dependent).groupby(units["unit"]).transform("sum")[heads]
    )
    joint = (
        (filers["status"] == "JOINT")
        & (facts.loc[heads, "A_SPOUSE"] > 0)
        & (facts.loc[heads, "A_SPOUSE"] == units.loc[heads, "spouse"])
    )
    return {
        "children": _totals(children, ["age", "claimant"], "PWGTP"),
        "units": _totals(filers, ["status", "children"], "weight"),
        "couples_filing_together": {
            "records": int(joint.sum()),
            "weighted": float(filers.loc[joint, "weight"].sum()),
        },
    }


def compare(source: AcsPumsSource) -> dict:
    after = _snapshot(source, family_links=True)
    before = _snapshot(source, family_links=False)
    if not before.index.equals(after.index):
        if len(before) != len(after) or not after.index.isin(before.index).all():
            raise ValueError("ACS person keys differ between runs")
        before = before.reindex(after.index)
    _check_scope(before, after)
    return {
        "off": _summarize(before, after),
        "on": _summarize(after, after),
    }


def _table(report):
    def national(run):
        rows = {}
        for row in run["children"]["national"]:
            rows[f"Child {row['age']} {row['claimant']}"] = row["weighted"]
        for row in run["units"]["national"]:
            rows[f"Unit {row['status']} children={row['children']}"] = row["weighted"]
        rows["Couples filing together"] = run["couples_filing_together"]["weighted"]
        return rows

    off, on = national(report["off"]), national(report["on"])
    lines = [f"{'National weighted counts':40} {'Off':>14} {'On':>14} {'Change':>14}"]
    for key in sorted(off.keys() | on.keys()):
        old, new = off.get(key, 0), on.get(key, 0)
        lines.append(f"{key:40} {old:14,.0f} {new:14,.0f} {new - old:+14,.0f}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--household-zip", type=Path, required=True)
    parser.add_argument("--person-zip", type=Path, required=True)
    parser.add_argument("--max-households", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    source = AcsPumsSource(
        args.household_zip, args.person_zip, max_households=args.max_households
    )
    try:
        report = compare(source)
    except ValueError:
        # Loader diagnostics can contain example person or household keys.
        parser.error("ACS source validation or family comparison failed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "family_links.json").write_text(json.dumps(report, indent=2))
    (args.output_dir / "family_links.txt").write_text(_table(report))


if __name__ == "__main__":
    main()

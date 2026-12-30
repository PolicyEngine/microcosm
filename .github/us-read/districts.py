"""Identify state totals and recover unfitted district controls from December's pinned feed."""
import json
import math
import sys
from collections import Counter
from pathlib import Path

from common import level, sha


FEED_SHA = "0211cf41883fa865e0c63e5d45a607fde498cf842c9ccca2c6978ee753017fc0"
SOI = {
    "adjusted_gross_income": "agi",
    "income_tax_liability_amount": "tax",
    "rental_royalty_income_amount": "rental",
    "eitc_amount": "eitc",
}
ROLES = {
    ("usda_snap", "snap_total"): "snap",
    ("usda_snap", "snap_households"): "snap_households",
    ("usda_snap", "snap_persons"): "snap_persons",
    ("cms_medicaid", "medicaid_enrollment"): "medicaid",
    ("ssa", "ssi_state_payments"): "ssi",
    ("ssa", "ssi_recipients"): "ssi_count",
}
EITC = (
    "eitc_no_children_amount", "eitc_one_child_amount",
    "eitc_two_children_amount", "eitc_three_or_more_children_amount",
)


def state_measure(row):
    m = row["metadata"]
    if level(m) != "state":
        return ""
    if row["family"] != "irs_soi":
        return ROLES.get((row["family"], m.get("target_role")), "")
    # The state AGI bands carry the same source_measure_id as the total.
    if ".state_broad." in row["name"] or ".state_eitc." in row["name"]:
        return SOI.get(m.get("source_measure_id"), "")
    return ""


def measures(rows):
    return [state_measure(r) for r in rows]


def comparisons(rows, districts, specs):
    """Use actual fitted membership and the release's nested district dollar targets."""
    districts = sorted(set(map(int, districts)))
    counts = Counter(d // 100 for d in districts)
    parents = {}
    fitted = {}
    for i, row in enumerate(rows):
        kind = state_measure(row)
        if kind in SOI.values():
            key = kind, int(row["metadata"]["state_fips"])
            assert key not in parents
            parents[key] = i
        if row["family"] == "irs_soi":
            assert row["name"] not in fitted
            fitted[row["name"]] = row
    assert set(parents) == {
        (k, s) for k in SOI.values() for s in counts
    }
    by_name = {s.name: s for s in specs}
    assert len(by_name) == len(specs)
    for name, row in fitted.items():
        spec = by_name[name]
        assert math.isclose(spec.value, row["target"], rel_tol=1e-12)
        for key in ("source_measure_id", "state_fips", "congressional_district_geoid"):
            assert spec.metadata.get(key) == row["metadata"].get(key)

    controls = {}
    for spec in specs:
        m = spec.metadata
        if level(m) == "state":
            assert spec.name in fitted
            continue
        assert level(m) == "congressional_district"
        d = int(m["congressional_district_geoid"])
        state = d // 100
        assert state == int(m["state_fips"]) and counts[state] > 1
        measure = m["source_measure_id"]
        # TY2023 omits district total A59660 (mixed units).
        assert measure != "eitc_amount"
        if measure not in (*EITC, "adjusted_gross_income", "income_tax_liability_amount"):
            continue
        if measure in EITC:
            parent = fitted[m["cross_grain_parent"]]["metadata"]
            assert parent["source_measure_id"] == measure and int(parent["state_fips"]) == state
        elif m.get("cross_grain_parent") != rows[parents[SOI[measure], state]]["name"]:
            assert measure == "adjusted_gross_income"  # district AGI classes
            continue
        assert (d, measure) not in controls and math.isfinite(spec.value) and spec.value > 0
        controls[d, measure] = spec

    # Aging and the crosswalk are in the compiled controls. The four EITC
    # amounts nest in their state components, not the separately rebased total.
    by_kind = {
        "agi": ("adjusted_gross_income",),
        "tax": ("income_tax_liability_amount",),
        "eitc": EITC,
    }
    assert set(controls) == {
        (d, m) for d in districts if counts[d // 100] > 1
        for ms in by_kind.values() for m in ms
    }
    held = {}
    report = []
    for d in districts:
        state = d // 100
        at_large = counts[state] == 1
        for kind, measures_for_kind in by_kind.items():
            index = parents[kind, state]
            if at_large:
                target, unseen = rows[index]["target"], False
            else:
                parts = [controls[d, m] for m in measures_for_kind]
                membership = {p.name not in fitted for p in parts}
                assert len(membership) == 1
                unseen = membership.pop()
                assert held.setdefault((kind, state), unseen) == unseen
                if not unseen and kind != "eitc":
                    continue
                target = math.fsum(p.value for p in parts)
            assert math.isfinite(target) and target > 0
            report.append(dict(kind=kind, district=d, target=target, parent=index,
                               at_large=at_large, held=unseen))
    return report


def holdouts(rows, districts, feed):
    import build_us_acs_local_release as release

    assert sha(feed) == FEED_SHA and len(rows) == 38_006
    districts = set(map(int, districts))
    counts = Counter(d // 100 for d in districts)
    assert len(counts) == 51 and sum(counts.values()) == 436
    assert {s for s, n in counts.items() if n == 1} == {2, 10, 11, 38, 46, 50, 56}
    registry, _ = release.state_admin_specs(feed, ["soi"], soi_mode="state_cd")
    specs = registry.specs
    assert len(specs) == 32_813 and all(s.family == "irs_soi" for s in specs)
    blocks = release.cd_surface.state_parent_reconciliation(specs)
    assert len(blocks) == 2_901 and all(b["ok"] for b in blocks)
    found = comparisons(rows, districts, specs)
    held = Counter(r["kind"] for r in found if r["held"])
    print("districts that the fit doesn't see", dict(held))
    assert set(held) == {"agi", "tax", "eitc"}
    return found


if __name__ == "__main__":
    import pandas as pd

    src, feed, out = map(Path, sys.argv[1:])
    rows_path = src / "rows.json"
    rows = json.loads(rows_path.read_text())["rows"]
    col = "congressional_district_geoid"
    homes = pd.read_parquet(src / "homes.parquet", columns=[col])
    assert len(homes) == 1_875_610 and homes[col].notna().all()
    result = holdouts(rows, homes[col].unique(), feed)
    out.write_text(json.dumps({"rows_sha256": sha(rows_path), "districts": result}, allow_nan=False))

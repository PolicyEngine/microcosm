"""Check the opt-in S1501 targets against the feed and the original receipt.

From this directory run
    python check_attainment.py <consumer_facts.jsonl> > attainment_comparison.json
"""

import argparse
import json
from pathlib import Path

from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.us_runtime import (
    default_congressional_district_vintage_crosswalk_path,
    load_congressional_district_vintage_crosswalk,
)
from microcosm.build.us_runtime.educational_attainment import (
    US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY,
    attainment_classes_from_metadata,
)
from microcosm.build.us_runtime.fiscal_targets import (
    compile_us_fiscal_target_registry,
    require_complete_us_s1501_attainment_cells,
)
from microcosm.build.us_runtime.medicaid_take_up import (
    apply_us_medicaid_enrollment_substitutions,
)

RECEIPT = (
    Path(__file__).resolve().parents[1]
    / "receipts/297-cps-educational-attainment-s1501.json"
)
CELLS_PER_STATE = 5
CELLS = 51 * CELLS_PER_STATE


def check(feed: Path) -> dict:
    artifact = load_ledger_consumer_artifact(feed)
    crosswalk = load_congressional_district_vintage_crosswalk(
        default_congressional_district_vintage_crosswalk_path()
    )

    def compile_registry(enabled):
        registry = compile_us_fiscal_target_registry(
            artifact.facts,
            target_period=2024,
            congressional_district_vintage_crosswalk=crosswalk,
            age_targets=True,
            attainment_targets=enabled,
        )
        return apply_us_medicaid_enrollment_substitutions(registry)[0]

    default = compile_registry(False)
    opt_in = compile_registry(True)
    require_complete_us_s1501_attainment_cells(opt_in.specs, artifact.facts)
    family = US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY
    unchanged = [s for s in opt_in.specs if s.family != family]
    if {(s.name, s.period): s for s in unchanged} != {
        (s.name, s.period): s for s in default.specs
    }:
        raise ValueError("Enabling attainment changed a default target")

    # Each cell, by its state and the published classes it counts.
    targets = {
        (s.metadata["state_fips"], attainment_classes_from_metadata(s.metadata)): s
        for s in opt_in.specs
        if s.family == family
    }
    if len(opt_in.specs) - len(default.specs) != CELLS or len(targets) != CELLS:
        raise ValueError(f"Expected {CELLS} additional attainment targets")

    details = {}
    totals = {}
    for fact in artifact.facts:
        layout = fact["layout"]
        if not layout["record_set_id"].startswith(
            "census_acs.acs1_2024.s1501.state_attainment_25_plus."
        ):
            continue
        state = fact["geography"]["id"].removeprefix("0400000US")
        kind = layout["table_record_kind"]
        if kind == "total":
            if state in totals:
                raise ValueError(f"Duplicate S1501 total for {state}")
            totals[state] = fact["value"]
        elif kind == "detail":
            cell = (state, layout["groupby_value_id"])
            if cell in details:
                raise ValueError(f"Duplicate S1501 detail for {cell}")
            details[cell] = (fact["lineage"]["source_record_id"], fact["value"])
        else:
            raise ValueError(f"Unexpected S1501 record kind {kind}")
    counted = [(state, label) for state, classes in targets for label in classes]
    if sorted(counted) != sorted(details):
        raise ValueError("The cells do not count each S1501 detail row exactly once")
    for (state, classes), spec in targets.items():
        rows = [details[state, label] for label in classes]
        if spec.value != sum(value for _, value in rows):
            raise ValueError(f"{spec.name} is not the sum of its S1501 rows")
        if len(rows) == 1 and spec.name != rows[0][0]:
            raise ValueError(f"{spec.name} does not name its S1501 row")
    sums = {}
    for (state, _), (_, value) in details.items():
        sums[state] = sums.get(state, 0) + value
    if sums != totals:
        raise ValueError("Attainment classes do not sum to the published totals")

    rows = json.loads(RECEIPT.read_text())["cells"]["rows"]
    if len(rows) != len(details) or details != {
        (r["state_fips"], r["category"]): (r["name"], r["target"]) for r in rows
    }:
        raise ValueError("The S1501 rows differ from the original receipt")

    return {
        "feed_sha256": artifact.facts_sha256,
        "receipt": RECEIPT.name,
        "default_targets": len(default.specs),
        "opt_in_targets": len(opt_in.specs),
        "unchanged_targets": len(unchanged),
        "added_family": family,
        "added_targets": len(targets),
        "state_totals_checked_including_dc": len(totals),
        "cells_per_state": CELLS_PER_STATE,
        "added_value_total": sum(s.value for s in targets.values()),
        "published_total": sum(totals.values()),
        "feed_rows_counted_once": len(details),
        "receipt_matches": len(rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feed", type=Path)
    print(json.dumps(check(parser.parse_args().feed), indent=2))

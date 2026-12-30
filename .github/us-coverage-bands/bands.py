"""How many distinct bands stand behind each coverage rule of the US release? Public facts, counts only. usage: bands.py FEED"""
import sys
from collections import Counter

sys.path.insert(0, "tools")
import build_us_fiscal_refresh_release as release

from microcosm.build import gates
from microcosm.build.us_runtime import fiscal_targets as ft

registry = release.compile_us_fiscal_target_registry(
    release.load_ledger_consumer_artifact(sys.argv[1]).facts, target_period=2024, age_targets=True,
    congressional_district_vintage_crosswalk=release.load_congressional_district_vintage_crosswalk(
        release.default_congressional_district_vintage_crosswalk_path()))
specs, _ = release._select_target_surface(registry.specs, "national_state")
entries = [gates._target_inventory_entry(s) for s in specs]
print("SPECS", len(registry.specs), len(entries))
KEYS = ("agi_lower_bound", "agi_upper_bound", "filing_status", "taxable_only")
for rule in ft.US_FISCAL_TARGET_COVERAGE_REQUIREMENTS:
    if rule.min_matches < 2 or rule.requirement_id.startswith("irs_state_agi_top_tail"):
        continue
    hit = [e for e in entries if gates._matches_target_requirement(e, rule)]
    where = Counter("state" if "state_fips" in e.metadata else "nation" for e in hit)
    bands = {w: {tuple(e.metadata.get(k) for k in KEYS[:2]) for e in hit if ("state_fips" in e.metadata) == (w == "state")} for w in ("nation", "state")}
    full = {w: sum(b == ("-inf", "inf") for b in bands[w]) for w in bands}
    print("RULE", rule.requirement_id, "min", rule.min_matches, "hits", len(hit), dict(where), "bands nation", len(bands["nation"]) - full["nation"],
          "bands state", len(bands["state"]) - full["state"], "states", len({e.metadata.get("state_fips") for e in hit} - {None}), "families", sorted({e.family for e in hit}))
    if rule.requirement_id == "irs_wages_distribution":
        for e in [e for e in hit if "state_fips" not in e.metadata][:4]:
            print("EXAMPLE", e.name, {k: v for k, v in e.metadata.items() if k in (*KEYS, "geography_scope", "source_measure_id", "measure_mode")})
        print("NATION BANDS", sorted(bands["nation"], key=str))

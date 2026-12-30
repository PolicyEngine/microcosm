"""Write every US target list as one JSON line per target: national with and without aged dollars, state and district, state and county. usage: specs_both.py FEED COUNTY_FACTS OUT"""
import dataclasses, json, sys
sys.path.insert(0, "tools")
import build_us_acs_local_release as local
from microcosm.build.us_runtime.county_facts import load_us_county_facts
from microcosm.build.us_runtime.congressional_district_vintage import (
    default_congressional_district_vintage_crosswalk_path as path, load_congressional_district_vintage_crosswalk as load)
from microcosm.build.us_runtime.fiscal_targets import compile_us_fiscal_target_registry as national

feed, county, out = sys.argv[1:4]
facts = local._ledger_feed_facts(feed)
def write(part, registry):
    registry = registry[0] if isinstance(registry, tuple) else registry
    specs = list(registry.specs)
    assert len(specs) > 1000, (part, len(specs))
    for spec in specs: file.write(json.dumps({"part": part, **dataclasses.asdict(spec)}, sort_keys=True, default=str) + "\n")
    print(part, len(specs), flush=True)
with open(out, "w") as file:
    for aged in (True, False):
        write(f"national, dollars aged {aged}", national(facts, target_period=2024, congressional_district_vintage_crosswalk=load(path()),
              age_targets=aged, allow_unaged_dollar_targets=not aged, student_loan_targets=True, attainment_targets=True))
    families = "snap,medicaid,soi,age,aca,ssa".split(",")
    write("state and district", local.state_admin_surface(feed, families, soi_mode="state_cd").registry)
    write("state and county", local.state_admin_surface(feed, families, soi_mode="state_county", county_facts=load_us_county_facts(county)).registry)

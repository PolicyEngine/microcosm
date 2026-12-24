"""Print the live value of every pin that depends on the facts feed, beside the pinned one. Reads only; needs the feed and the county facts."""
import hashlib, importlib.util, json, os, pathlib, sys, tempfile
root = pathlib.Path.cwd(); T = root / "packages/microcosm-build/tests/engine_free/us"; sys.path[:0] = [str(root), str(root / "tools")]
def load(name):
    spec = importlib.util.spec_from_file_location(name, T / f"{name}.py"); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
def say(what, pinned, live): print("same" if pinned == live else "MOVED", what, "pinned", pinned, "live", live, flush=True)
from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
from microcosm.build.us_runtime import default_congressional_district_vintage_crosswalk_path as where, load_congressional_district_vintage_crosswalk as read
from microcosm.build.us_runtime import fiscal_targets as ft
from microcosm.build.us_runtime.county_facts import load_us_county_facts
from microcosm.build.us_runtime.medicaid_take_up import apply_us_medicaid_enrollment_substitutions as substitute
from microcosm.calibrate import TargetRegistry
r, m = load("test_us_fiscal_target_registers"), load("test_us_target_sets")
feed = os.environ["MICROCOSM_US_CHRONICLE_FACTS"]; county = load_us_county_facts(os.environ["MICROCOSM_US_CHRONICLE_COUNTY_FACTS"])
facts, cross = load_ledger_consumer_artifact(feed).facts, read(where())
for label, pinned in r.PINNED_COMPILES.items():
    reg = ft.compile_us_fiscal_target_registry(facts, target_period=2024, congressional_district_vintage_crosswalk=cross, **r.COMPILE_FLAGS[label])
    with tempfile.TemporaryDirectory() as d: live = (len(reg.specs), reg.version, hashlib.sha256(reg.to_json(pathlib.Path(d) / "a.json").read_bytes()).hexdigest())
    say(f"PINNED_COMPILES[{label}]", pinned, live)
    if label == "aged": national = reg
receipt = ft.us_fiscal_target_exclusion_receipt(facts, target_period=2024, congressional_district_vintage_crosswalk=cross)
say("PINNED_EXCLUSION_RECEIPT_SHA256", r.PINNED_EXCLUSION_RECEIPT_SHA256, hashlib.sha256(json.dumps(receipt, indent=1, default=str).encode()).hexdigest())
national, _ = substitute(national); nat = m._load_tool("build_us_fiscal_refresh_release"); loc = m._load_tool("build_us_acs_local_release")
for mode, pinned in m.PINNED_NATIONAL.items():
    kept, _ = nat._select_target_surface(national.specs, mode); say(f"PINNED_NATIONAL[{mode}]", pinned, (len(kept), TargetRegistry(list(kept), country="us").version))
    if mode == "national_state":
        live = m.target_set_census(kept, m.us_target_set_declaration(m.NATIONAL_PRODUCT, mode).level_rule)
        for cell in sorted(set(live) | set(m.PINNED_NATIONAL_STATE_CENSUS)): say(f"CENSUS{cell}", m.PINNED_NATIONAL_STATE_CENSUS.get(cell), live.get(cell))
for name, families, left in (("PINNED_LOCAL", loc.LEGACY_FAMILIES, m.PINNED_LOCAL_LEVELS_LEFT_OUT), ("PINNED_LOCAL_WITH_AGE", f"{loc.LEGACY_FAMILIES},{loc.AGE_FAMILY}", m.PINNED_LOCAL_LEVELS_LEFT_OUT_WITH_AGE), ("PINNED_LOCAL_DEFAULT", loc.DEFAULT_FAMILIES, m.PINNED_LOCAL_LEVELS_LEFT_OUT_DEFAULT)):
    for mode, pinned in getattr(m, name).items():
        extra = {"county_facts": county} if mode == loc.SOI_MODE_STATE_COUNTY else {}
        s = loc.state_admin_surface(feed, families.split(","), soi_mode=mode, **extra); live = (len(s.registry.specs), s.registry.version)
        say(f"{name}[{mode}]", pinned, live[0] if isinstance(pinned, int) else live); out = {(x["family"], x["geography_level"]): x["targets"] for x in s.levels_left_out}
        for cell in sorted(set(out) | set(left[mode])): 
            if out.get(cell) != left[mode].get(cell): say(f"{name}[{mode}] left out {cell}", left[mode].get(cell), out.get(cell))

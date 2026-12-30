"""Write the state and district file's targets as one JSON line each. usage: specs.py FEED OUT [growth]"""
import dataclasses, json, sys
sys.path.insert(0, "tools")
import build_us_acs_local_release as local

feed, out, growth = sys.argv[1], sys.argv[2], len(sys.argv) > 3
options = {}
if growth:
    from microcosm.build.us_runtime.measure_growth import load_measure_growth
    options["measure_growth"] = load_measure_growth()
surface = local.state_admin_surface(feed, "snap,medicaid,soi,age,aca,ssa".split(","), soi_mode="state_cd", **options)
with open(out, "w") as file:
    for part, registry in (("selected", surface.registry), ("compiled", surface.compiled_registry)):
        registry = registry[0] if isinstance(registry, tuple) else registry
        specs = list(registry.specs)
        for spec in specs:
            file.write(json.dumps({"part": part, **dataclasses.asdict(spec)}, sort_keys=True, default=str) + "\n")
        print(part, len(specs))

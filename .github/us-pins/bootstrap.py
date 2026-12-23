"""Write us/spec/sources.yaml and take_up.yaml from the live stage file, so the full US bundle generator can start.

Why: the generator's imputation domain imports the QRF worker in a clean child process. That child reads the sources.yaml on
disk and checks it against sources.schema.json. When the schema needs keys the old file lacks, the child stops and nothing is written.
These two domains don't need that child, so write them first with the generator's own functions.

Usage: python bootstrap_bundle.py <repository root> <us package folder to write into> [--no-engine]
--no-engine: skip the take_up builder, which needs policyengine-us, and only move its one changed operation number (testing only).
"""
import importlib.util, json, pathlib, sys
root, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("us_bundle_generator", root / "tools/generate_us_bundle_from_constants.py")
gen = importlib.util.module_from_spec(spec); sys.modules[spec.name] = gen; spec.loader.exec_module(gen)
engine = "--no-engine" not in sys.argv
docs = gen.build_documents(("sources", "take_up") if engine else ("sources",))
from microcosm.build.spec_engine import load_schema_registry
for name, doc in docs.items():
    load_schema_registry().validate(doc, name.replace(".yaml", ".schema.json"))
    (out / "spec" / name).write_bytes(gen.render_yaml(name, doc)); print("wrote", out / "spec" / name)
if not engine:
    stage = next(s for s in json.loads((root / "packages/microcosm-build/src/microcosm/build/us/source_stages.json").read_text())["stages"] if s["stage"] == "acs_rent")
    live = [o["kind"] for o in stage["operations"]].index("impute_housing_assistance_to_puf_support")
    path = out / "spec/take_up.yaml"; text = path.read_text()
    old = "        operation_index: 3\n        operation_id: impute_housing_assistance_to_puf_support\n"
    now = old.replace(": 3", f": {live}")
    assert live == 4 and text.count(old) + text.count(now) == 1, (live, text.count(old), text.count(now))
    path.write_text(text.replace(old, now)); print("take_up.yaml: housing-assistance step is now", live)

"""Write spec/take_up.yaml with the bundle generator's own bytes, before the tools whose child processes read it.

Needed whenever take_up_contract.json changed, version strings included: the generator's other domains start a clean child that loads
the checked-in take_up.yaml, so the file has to be current first. --engine-lock-only builds it in memory but doesn't write it.
"""
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("generate_us_bundle", Path("tools/generate_us_bundle_from_constants.py").resolve())
gen = importlib.util.module_from_spec(spec); sys.modules["generate_us_bundle"] = gen; spec.loader.exec_module(gen)
doc = gen.build_documents(("take_up",))["take_up.yaml"]; path = gen.DEFAULT_OUTPUT_DIR / "take_up.yaml"; new = gen.render_yaml("take_up.yaml", doc)
print("programs", len(doc["programs"]), "changed" if path.read_bytes() != new else "unchanged"); path.write_bytes(new)

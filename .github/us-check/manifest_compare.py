import json, sys
sys.path.insert(0, "tools")
import build_us_release_input_coverage_manifest as m
new = json.dumps(m.build_manifest(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
old = m.MANIFEST_PATH.read_text(encoding="utf-8")
print("manifest identical:", new == old); sys.exit(new != old)

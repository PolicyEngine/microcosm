## 7. Regenerate the golden file

After reviewing the diff of the Belgian package, from the repository root:

```bash
uv run --no-sync python - <<'PY'
import importlib.util
from pathlib import Path
from microcosm.build.trace import canonical_json_bytes

tests = Path("packages/microcosm-build/tests")
spec = importlib.util.spec_from_file_location("cs", tests / "engine_free/shared/test_country_spec.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
(tests / "golden/be_country_spec.json").write_bytes(
    canonical_json_bytes(module._loaded_spec_summary("be"))
)
PY
```

If the import can't find `test_support`, put the repository root on `PYTHONPATH`. Only `fingerprint` and the `resource_hashes` listed in `pins.md` should move.

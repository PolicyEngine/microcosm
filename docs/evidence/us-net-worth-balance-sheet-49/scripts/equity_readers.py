"""Which policyengine-us files read the three balance-sheet equity inputs.

A text search of the installed package's variables and parameters (the version
the PR worktree's venv pins). Usage: equity_readers.py <out.json>.
"""

import importlib.metadata
import json
import sys
from pathlib import Path

import policyengine_us

root = Path(policyengine_us.__file__).parent
out = {"policyengine_us": importlib.metadata.version("policyengine-us")}
for name in (
    "home_equity",
    "household_business_assets_equity",
    "household_other_real_estate_equity",
):
    hits = []
    for kind in ("variables", "parameters"):
        for path in sorted((root / kind).rglob("*")):
            if path.suffix in (".py", ".yaml"):
                text = path.read_text(errors="ignore")
                if f'"{name}"' in text or f"'{name}'" in text or f"- {name}\n" in text:
                    hits.append(str(path.relative_to(root)))
    out[name] = [h for h in hits if not h.endswith(f"/{name}.py")]
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))

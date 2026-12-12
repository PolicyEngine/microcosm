"""Which policyengine-us files read assessed_property_value or primary_residence_value.

A text search of the installed package's variables and parameters (the version
the PR worktree's venv pins). Usage: property_value_consumers.py <out.json>.
"""

import importlib.metadata
import json
import sys
from pathlib import Path

import policyengine_us

root = Path(policyengine_us.__file__).parent


def readers(name):
    hits = {"variables": [], "parameters": []}
    for kind in hits:
        for path in sorted((root / kind).rglob("*")):
            if path.suffix in (".py", ".yaml") and name in path.read_text(
                errors="ignore"
            ):
                hits[kind].append(str(path.relative_to(root)))
    return hits


out = {"policyengine_us": importlib.metadata.version("policyengine-us")}
for name in ("assessed_property_value", "primary_residence_value"):
    hits = readers(name)
    own = f"{name}.py"
    hits["variables"] = [p for p in hits["variables"] if not p.endswith("/" + own)]
    out[name] = {
        "variable_count": len(hits["variables"]),
        "parameter_count": len(hits["parameters"]),
        **hits,
    }
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(
    {
        k: (v if isinstance(v, str) else (v["variable_count"], v["parameter_count"]))
        for k, v in out.items()
    }
)

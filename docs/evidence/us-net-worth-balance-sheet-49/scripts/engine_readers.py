"""Which policyengine-us files name the balance-sheet inputs and net_worth.

A text search of the installed package's variables and parameters, found
without importing it. A file is a reader if it names the variable as a quoted
string or a YAML list item and is not the variable's own definition file.
Usage: engine_readers.py <out.json>.
"""

import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

root = Path(importlib.util.find_spec("policyengine_us").submodule_search_locations[0])
names = (
    "net_worth",
    "home_equity",
    "household_business_assets_equity",
    "household_other_real_estate_equity",
    "household_rental_property_equity",
    "household_vehicles_equity",
    "spm_unit_assets",
)
out = {"policyengine_us": importlib.metadata.version("policyengine-us"), "readers": {}}
files = [
    path
    for kind in ("variables", "parameters")
    for path in sorted((root / kind).rglob("*"))
    if path.suffix in (".py", ".yaml")
]
texts = {path: path.read_text(errors="ignore") for path in files}
for name in names:
    hits = [
        str(path.relative_to(root))
        for path, text in texts.items()
        if (f'"{name}"' in text or f"'{name}'" in text or f"- {name}\n" in text)
        and not path.name == f"{name}.py"
    ]
    out["readers"][name] = hits
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: len(v) for k, v in out["readers"].items()}))

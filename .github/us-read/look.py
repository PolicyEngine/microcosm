"""The comparison's table, and the loader's own counts from the same homes. Public Census files."""
import json, sys, time
from pathlib import Path
import pandas as pd
out, acs, homes = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
print((out / "family_links.txt").read_text())
report = json.loads((out / "family_links.json").read_text())
for run in ("off", "on"):
    rows = report[run]["units"]["national"]
    by = {}
    for r in rows: by[r["status"]] = by.get(r["status"], 0) + r["weighted"]
    print(run, "units", round(sum(by.values())), {k: round(v) for k, v in sorted(by.items())})
from microcosm.build.us_runtime.acs_pums import AcsPumsSource, load_acs_pums_tables
from microcosm.build.us_runtime import acs_pums
# The loader's own receipt, on a small share, with its time.
began = time.time()
frame, meta = acs_pums.build_acs_pums_unit_frame(
    AcsPumsSource(acs / "csv_hus.zip", acs / "csv_pus.zip", max_households=min(homes, 60000)), family_links=True, family_link_tables={})
print(json.dumps(meta["family_links"], indent=1)); print(round(time.time() - began), "s")

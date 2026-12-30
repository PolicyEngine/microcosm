"""Count blanks in the columns that transport builds would now refuse. Prints counts only."""
import sys, os, subprocess, tempfile
import pandas as pd
ROOT = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
COLUMNS = ["pre_subsidy_rent", "home_mortgage_interest", "real_estate_taxes"]
for name in sys.argv[1:]:
    path = os.path.join(tempfile.gettempdir(), "donor.h5")
    subprocess.run(["curl", "-sSfL", "-o", path, ROOT + name], check=True)
    with pd.HDFStore(path, "r") as store:
        person = store["person"]
        print(name.split("/")[0], len(person), {c: int(person[c].isna().sum()) if c in person else "no such column" for c in COLUMNS}, "columns with any blank:", sorted(c for c in person if person[c].isna().any())[:15], flush=True)
    os.remove(path)

"""Hash the SCF donor table as the loader builds it, to show a loader edit moves no value."""

import hashlib
import json
import subprocess
import sys

import pandas as pd

from microcosm.build.us_runtime import scf_wealth as w

path = "/Users/maxghenis/.cache/microcosm/scf/ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a/rscfp2022.dta"
file_sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
donor = w.load_scf_2022_financial_asset_donor(
    path, expected_member_sha256=w.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
)
h = hashlib.sha256()
for column in sorted(donor.columns):
    h.update(column.encode())
    h.update(str(donor[column].dtype).encode())
    h.update(pd.util.hash_pandas_object(donor[column], index=True).to_numpy().tobytes())
head = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True
).stdout.strip()
dirty = subprocess.run(
    ["git", "status", "--porcelain", "--", "packages"], capture_output=True, text=True
).stdout.strip()
out = {
    "head": head,
    "packages_dirty": bool(dirty),
    "file_sha256": file_sha,
    "rows": int(len(donor)),
    "columns": int(donor.shape[1]),
    "donor_sha256": h.hexdigest(),
}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)

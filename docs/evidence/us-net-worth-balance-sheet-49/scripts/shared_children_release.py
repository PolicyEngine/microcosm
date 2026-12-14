"""Does the shared predictor table's child count match the carried one on the 2026-11-15 release?

Calls main's _own_children_in_household keyed on person_household_id (what both
SCF draws read since microcosm#2021) and compares it with the carried
own_children_in_household on every person and on is_household_head rows.
"""

import json
import sys

import pandas as pd

from microcosm.build.us_runtime.eligibility_inputs import _own_children_in_household

R = "/Users/maxghenis/.cache/huggingface/hub/datasets--policyengine--populace-us/snapshots/f188b6a5f9277ee2cec8ce06043f9315cc9e4502/releases/microcosm-us-2024-national/populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9/microcosm_us_2024.h5"
with pd.HDFStore(R, "r") as st:
    want = [
        "A_LINENO",
        "PEPAR1",
        "PEPAR2",
        "PH_SEQ",
        "person_household_id",
        "is_household_head",
        "own_children_in_household",
    ]
    p = st.select("person", columns=want).reset_index(drop=True)
shared = _own_children_in_household(p, household_column="person_household_id")
carried = pd.to_numeric(p["own_children_in_household"], errors="coerce").to_numpy(
    dtype=float
)
head = p["is_household_head"].astype(bool).to_numpy()
differ = shared != carried
out = {
    "persons": int(len(p)),
    "persons_shared_differs_from_carried": int(differ.sum()),
    "heads": int(head.sum()),
    "heads_shared_differs_from_carried": int((differ & head).sum()),
    "heads_with_children_shared": int(((shared > 0) & head).sum()),
}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))

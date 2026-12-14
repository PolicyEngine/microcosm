"""Means-tested consumers of the three new balance-sheet inputs (engine walk).

Run from the worktree: uv run --no-sync python <this> > results/fill_consumers.json
"""

import json

from microcosm.build.us_runtime.acs_local_reviewed_fill_consumers import (
    load_reviewed_fill_consumer_register,
    means_tested_consumers,
)
from microcosm.frame.adapters.policyengine_us import (
    PolicyEngineUSVariableMetadataIndex,
)

document = load_reviewed_fill_consumer_register()
programs = {p: tuple(spec["roots"]) for p, spec in document["programs"].items()}
index = PolicyEngineUSVariableMetadataIndex(follow_helpers=True)
out = {}
for column in (
    "home_equity",
    "household_business_assets_equity",
    "household_other_real_estate_equity",
    "net_worth",
):
    out[column] = {
        k: list(v) for k, v in means_tested_consumers(column, index, programs).items()
    }
print(json.dumps(out, indent=2, sort_keys=True))

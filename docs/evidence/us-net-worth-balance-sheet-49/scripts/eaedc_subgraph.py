"""The dependency subgraph from household_other_real_estate_equity to each register program.

Walks PolicyEngineUSVariableMetadataIndex(follow_helpers=True) consumer receipts
forward from the column, as means_tested_consumers does, keeping every edge.
Then, with the two behavioral-response nodes cut (they return 0 in a pass
without a reform), lists the programs still reached and every edge on a path
from the column to each of them. Usage: eaedc_subgraph.py <out.json>.
"""

import json
import sys
from collections import deque

from microcosm.build.us_runtime.acs_local_reviewed_fill_consumers import (
    load_reviewed_fill_consumer_register,
)
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSVariableMetadataIndex

COLUMN = "household_other_real_estate_equity"
CUT = {"labor_supply_behavioral_response", "capital_gains_behavioral_response"}
doc = load_reviewed_fill_consumer_register()
root_of = {r: p for p, spec in doc["programs"].items() for r in spec["roots"]}
index = PolicyEngineUSVariableMetadataIndex(follow_helpers=True)


def consumers(name):
    try:
        return sorted({r.consumer for r in index.consumer_receipts(name)})
    except ValueError:
        if name == COLUMN:
            raise
        return []


def walk(cut):
    edges, seen, queue = {}, {COLUMN}, deque([COLUMN])
    while queue:
        node = queue.popleft()
        if node in cut:
            continue
        edges[node] = consumers(node)
        for c in edges[node]:
            if c not in seen:
                seen.add(c)
                queue.append(c)
    return edges, seen


out = {}
for label, cut in (("all", set()), ("without_behavioral_responses", CUT)):
    edges, seen = walk(cut)
    reverse = {}
    for a, cs in edges.items():
        for c in cs:
            reverse.setdefault(c, set()).add(a)
    programs = {}
    for root, program in root_of.items():
        if root not in seen:
            continue
        anc, q = {root}, deque([root])
        while q:
            n = q.popleft()
            for a in reverse.get(n, ()):
                if a not in anc:
                    anc.add(a)
                    q.append(a)
        sub = sorted(f"{a} > {c}" for a in anc for c in edges.get(a, []) if c in anc)
        programs.setdefault(program, {})[root] = {
            "nodes": len(anc),
            "edges": sub
            if len(sub) <= 400
            else sub[:400] + [f"... {len(sub) - 400} more"],
        }
    out[label] = {"reached_nodes": len(seen), "programs": programs}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print({k: (v["reached_nodes"], sorted(v["programs"])) for k, v in out.items()})

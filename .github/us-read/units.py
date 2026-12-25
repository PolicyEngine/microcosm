"""Run one engine on the public file and keep the form's lines for every unit. usage: units.py <h5> <out.npz> <log.json> <k:of> <blocks>"""

import gc
import json
import resource
import sys
import time
from importlib import metadata

import numpy as np
import pandas as pd

T0 = time.time()
YEAR = 2024
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
UNIT = (
    "adjusted_gross_income", "ctc", "ctc_phase_out", "ctc_limiting_tax_liability", "ctc_phase_in", "ctc_phase_in_relevant_earnings", "ctc_refundable_maximum", "refundable_ctc",
    "ctc_social_security_tax", "ctc_tax_liability_after_preceding_credits", "eitc", "income_tax_before_credits", "income_tax", "tax_unit_earned_income", "agi_plus_section_911_931_933_exclusions",
    "tax_unit_is_filer", "tax_unit_is_required_to_file", "eligible_for_refundable_credits", "would_file_taxes_voluntarily", "would_file_if_eligible_for_refundable_credit", "takes_up_eitc",
    "refundable_ctc_barred_by_section_911_exclusion", "head_or_spouse_is_dependent_elsewhere", "filer_meets_ctc_identification_requirements",
)
PERSON = ("age", "is_tax_unit_dependent", "is_tax_unit_head_or_spouse", "ctc_qualifying_child", "ctc_child_individual_maximum", "ctc_adult_individual_maximum", "has_tin", "employment_income", "is_full_time_student", "claimed_as_dependent_on_another_return")
WORDS = ("ssn_card_type", "immigration_status")


def say(*words):
    print(f"[{time.time() - T0:6.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:5.1f}G]", *words, flush=True)


def main():
    path, target, log, piece, blocks = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(':')], int(sys.argv[5])
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    note = {"versions": {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "numpy", "pandas")}}
    say(note)
    whole = USSingleYearDataset(file_path=path)
    tables = {k: t.reset_index(drop=True) for k, t in zip(whole.table_names, whole.tables, strict=True)}
    del whole
    order = tables["household"]["household_id"].to_numpy()
    order = order[piece[0] :: piece[1]]
    note["columns"] = {k: [c for c in t.columns if any(w in c.lower() for w in ("ssn", "tin", "file", "takes_up", "would", "claim", "immig", "ctc", "depend", "head", "role", "channel"))] for k, t in tables.items()}
    note["flags"] = {}
    for k in ("person", "tax_unit"):
        for c in note["columns"][k]:
            v = tables[k][c]
            if v.dtype.kind in "biuf" and v.nunique() <= 5:
                note["flags"][f"{k}.{c}"] = {str(a): int(b) for a, b in v.value_counts().items()}
    unit_parts, person_parts = [], []
    person = tables["person"]
    for block in np.array_split(order, blocks):
        keep = set(block.tolist())
        p = person[person["person_household_id"].isin(keep)].reset_index(drop=True)
        cut = {"person": p, "household": tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)}
        for g in GROUPS[1:]:
            cut[g] = tables[g][tables[g][f"{g}_id"].isin(set(p[f"person_{g}_id"]))].reset_index(drop=True)
        sim = Microsimulation(dataset=USSingleYearDataset(**cut, time_period=YEAR))
        have = sim.tax_benefit_system.variables

        def get(name):
            got = sim.calculate(name, YEAR)
            got = getattr(got, "values", got)
            return np.asarray(got.decode_to_str() if hasattr(got, "decode_to_str") else got)

        u = {"id": get("tax_unit_id").astype(np.int64)}
        for name in UNIT:
            if name in have:
                u[name] = get(name).astype(np.float32)
        u["status"] = get("filing_status").astype(str)
        q = {"id": get("person_id").astype(np.int64)}
        for name in PERSON:
            if name in have:
                q[name] = get(name).astype(np.float32)
        for name in WORDS:
            if name in have:
                q[name] = get(name).astype(str)
        row = p.set_index("person_id").reindex(q["id"])
        q["unit"] = row["person_tax_unit_id"].to_numpy(np.int64)
        q["home"] = row["person_household_id"].to_numpy(np.int64)
        q["second"] = row["person_support_channel"].astype(str).to_numpy() != "asec"
        for c in ("PRCITSHP",):
            if c in row:
                q[c] = row[c].fillna(0).to_numpy(np.int16)
        q["source_year"] = row["source_year"].to_numpy(np.int16)
        note["missing"] = [n for n in UNIT + PERSON + WORDS if n not in have]
        unit_parts.append(u)
        person_parts.append(q)
        del sim, cut
        gc.collect()
        say("block", len(unit_parts))
    out = {f"u {k}": np.concatenate([b[k] for b in unit_parts]) for k in unit_parts[0]}
    out |= {f"p {k}": np.concatenate([b[k] for b in person_parts]) for k in person_parts[0]}
    np.savez(target, **out)
    json.dump(note, open(log, "w"), indent=1, default=str)
    say("written")


if __name__ == "__main__":
    main()

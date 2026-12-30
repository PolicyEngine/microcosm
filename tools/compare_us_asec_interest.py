"""Compare legacy and current sparse person pruning on seeded synthetic households."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from microcosm.build.us_runtime import puf_support

BASE = "90d06b28f100ce9520b7e88ba525f0d50a2c9e68"
INTEREST = "taxable_interest_income"


def original_module():
    root = Path(__file__).resolve().parents[1]
    path = Path(puf_support.__file__).relative_to(root)
    source = subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=root)
    module = ModuleType("original_puf_support")
    sys.modules[module.__name__] = module
    exec(compile(source, f"{BASE}:{path}", "exec"), vars(module))
    return module


def main():
    original = original_module()
    rng = np.random.default_rng(20241275)
    sizes = rng.integers(1, 6, 2000)
    units = np.arange(2 * len(sizes))
    counts = np.tile(sizes, 2)
    ids = units.repeat(counts)
    positions = np.arange(len(ids)) - (counts.cumsum() - counts)[ids]
    spouse = (positions == 1) & np.tile(rng.random(len(sizes)) < 0.5, 2)[ids]
    roles = np.select([positions == 0, spouse], ["head", "spouse"], "dependent")
    weights = np.tile(rng.integers(1, 10, len(sizes)), 2)
    person = pd.DataFrame({"person_tax_unit_id": ids, "person_household_id": ids})
    tax_unit = pd.DataFrame({"tax_unit_id": units})
    for entity, table, keys in (("person", person, ids), ("tax_unit", tax_unit, units)):
        rank = puf_support.support_clone_index_column(entity)
        table[rank] = (keys // len(sizes)).astype(str)
        table[puf_support.support_channel_column(entity)] = np.where(
            keys < len(sizes), "asec", puf_support.PUF_TAX_DETAIL_SUPPORT_CHANNEL
        )
    columns = (
        INTEREST,
        "alimony_income",
        "educator_expense",
        "domestic_production_ald",
    )
    for column in columns:
        draws = rng.integers(1, 1001, len(ids))
        person[column] = np.where(rng.random(len(ids)) < 0.7, draws, 0.0)
    native = ids < len(sizes)
    person.loc[native, INTEREST] *= 0.68
    tables = {
        "person": person,
        "tax_unit": tax_unit,
        "household": pd.DataFrame({"household_id": units}),
    }

    def run(module, strict):
        result = {key: table.copy() for key, table in tables.items()}
        for column in columns:
            module._sparsify_tax_unit_person_output_to_donor_positive_rate(
                result,
                column=column,
                donor_positive_rate=0.35,
                household_weights=weights,
                return_holders=roles != "dependent",
                person_clone_index=module.support_clone_index_column("person"),
                tax_unit_clone_index=module.support_clone_index_column("tax_unit"),
                puf_role_only=strict,
            )
        return result

    print(f"2024 synthetic survey people: {native.sum()}, plus matching copies")
    for strict in (False, True):
        old, new = run(original, strict), run(puf_support, strict)
        expected = old["person"].copy()
        expected.loc[native, INTEREST] = person.loc[native, INTEREST]
        if strict:
            pd.testing.assert_frame_equal(expected, old["person"], check_exact=True)
        for entity in tables:
            pd.testing.assert_frame_equal(
                new[entity],
                expected if entity == "person" else old[entity],
                check_exact=True,
            )
        before, after = old["person"][INTEREST], new["person"][INTEREST]
        changed = before != after
        print(f"{strict=}, changed columns: {[INTEREST] if changed.any() else []}")
        if changed.any():
            print(
                pd.crosstab(
                    [sizes[ids[changed]], roles[changed]],
                    before[changed].to_numpy() == 0,
                    rownames=["size", "role"],
                    colnames=["formerly zero"],
                    margins=True,
                )
            )
            for values in (before, after):
                print("Weighted survey total", values[native] @ weights[ids[native]])


if __name__ == "__main__":
    main()

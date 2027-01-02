"""Show how far one draw of donors moves the release's totals by chance.

Draws donors for the whole release under many seeds and compares the mean of
the draws with the exact expectation. Run from the repository root, with the
same inputs as ``tools/build_us_meps_medical_spending.py``:

    uv run python experiments/us-meps-medical-spending/seeds.py \
        --dataset H5 --build-id ID --asec-source 2023=ZIP ... --coverage DIR --out FILE
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from microcosm.build.us_runtime.meps_medical_spending import (
    SPENDING_COLUMNS,
    expected_medical_spending,
    fetch_meps_public_file,
    impute_meps_medical_spending,
    load_meps_medical_spending_donors,
    person_medical_spending_predictors,
    read_calculated_coverage,
)

_TOOL = (
    Path(__file__).parents[2] / "tools" / "build_us_meps_medical_spending.py"
).resolve()


def main() -> None:
    spec = importlib.util.spec_from_file_location(_TOOL.stem, _TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--build-id", required=True)
    parser.add_argument(
        "--asec-source", type=tool._asec_source, action="append", required=True
    )
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    donors = load_meps_medical_spending_donors(fetch_meps_public_file())
    persons = tool.read_persons(args.dataset)
    dataset_sha256 = tool._sha256(args.dataset)
    calculated, engine = read_calculated_coverage(
        args.coverage, persons.person_id, dataset_sha256
    )
    predictors = person_medical_spending_predictors(
        persons, dict(args.asec_source), calculated
    )
    identity = persons.source_year.astype(str) + ":" + persons.PERIDNUM.astype(str)

    def totals(spending: pd.DataFrame) -> pd.Series:
        columns = list(SPENDING_COLUMNS)
        return spending[columns].mul(persons.weight, axis=0).sum() / 1e9

    draws = pd.DataFrame(
        {
            seed: totals(
                impute_meps_medical_spending(predictors, donors, identity, seed=seed)
            )
            for seed in range(args.seeds)
        }
    )
    table = pd.DataFrame(
        {
            "expectation": totals(expected_medical_spending(predictors, donors)),
            "mean_of_draws": draws.mean(axis=1),
            "standard_deviation": draws.std(axis=1),
            "lowest": draws.min(axis=1),
            "highest": draws.max(axis=1),
        }
    ).round(2)
    receipt = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "microcosm_commit": tool._commit(),
        "build_id": args.build_id,
        "dataset_sha256": dataset_sha256,
        "policyengine_us": engine["policyengine_us"],
        "seeds": args.seeds,
        "billions": json.loads(table.to_json(orient="index")),
    }
    args.out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(table.to_string())


if __name__ == "__main__":
    main()

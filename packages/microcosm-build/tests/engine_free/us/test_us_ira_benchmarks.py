"""Pin the six observations transcribed in draft #1203."""

import json
from importlib.resources import files


def test_ira_benchmarks():
    data = json.loads(
        files("microcosm.build.us_runtime.data")
        .joinpath("ira_benchmarks.json")
        .read_text()
    )
    assert data["use"] == "validation_only"
    assert data["money_unit"] == "thousand_usd"
    assert [
        (row["year"], row["variable"], row["count"], row["amount_thousands"])
        for row in data["observations"]
    ] == [
        (2022, "traditional_ira_contributions", 5900726, 25807585),
        (2022, "roth_ira_contributions", 9170792, 30584013),
        (2023, "traditional_ira_contributions", 5873053, 26901749),
        (2023, "roth_ira_contributions", 9488414, 32809393),
        (2022, "traditional_ira_deduction", 2430935, 13166590),
        (2023, "traditional_ira_deduction", 2503934, 13771289),
    ]
    for row in data["observations"]:
        table = data["tables"][row["variable"]]
        deduction = row["variable"] == "traditional_ira_deduction"
        assert table["count_unit"] == ("return" if deduction else "taxpayer")
        assert table["cells"] == ("TBL14!DT9:DU9" if deduction else "Estimates!B7:C7")
        suffix = {
            "traditional_ira_contributions": "05ira.xlsx",
            "roth_ira_contributions": "06ira.xlsx",
            "traditional_ira_deduction": "14ar.xls",
        }[row["variable"]]
        expected = f"https://www.irs.gov/pub/irs-soi/{row['year'] % 100}in{suffix}"
        assert row["url"] == expected
        assert len(bytes.fromhex(row["sha256"])) == 32

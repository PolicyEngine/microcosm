import json
from zipfile import ZipFile

import pandas as pd
import pytest

from tools import compare_us_acs_family_links as tool


def test_compare_family_links_at_survey_weights(tmp_path, capsys):
    household = tmp_path / "homes.zip"
    person = tmp_path / "people.zip"
    with ZipFile(household, "w") as archive:
        archive.writestr(
            "psam_husa.csv",
            "SERIALNO,ST,PUMA,WGTP,NP,ADJHSG,TEN,BDSP,RNTP,GRNTP,TAXAMT,TYPEHUGQ\n"
            "privateA,06,100,12,4,1000000,1,2,,,2000,1\n"
            "privateB,25,100,21,1,1000000,1,1,,,2000,1\n",
        )
    with ZipFile(person, "w") as archive:
        archive.writestr(
            "psam_pusa.csv",
            "SERIALNO,SPORDER,RELSHIPP,AGEP,SEX,MAR,SFN,SFR,ADJINC,WAGP,"
            "SEMP,SSP,SSIP,RETP,INTP,PWGTP,OCCP,INDP,WKWN,ESR\n"
            "privateB,1,20,37,1,5,,,1000000,50000,0,0,0,0,0,19,,,,\n"
            "privateA,1,20,55,1,5,,,1000000,50000,0,0,0,0,0,15,,,,\n"
            "privateA,2,25,30,1,1,1,2,1000000,50000,0,0,0,0,0,16,,,,\n"
            "privateA,3,32,30,2,1,1,2,1000000,50000,0,0,0,0,0,17,,,,\n"
            "privateA,4,30,4,1,5,1,4,1000000,0,0,0,0,0,0,18,,,,\n",
        )
    tool.main(
        [
            "--household-zip",
            str(household),
            "--person-zip",
            str(person),
            "--output-dir",
            str(tmp_path),
            "--max-households",
            "2",
        ]
    )
    payload = (tmp_path / "family_links.json").read_text()
    text = (tmp_path / "family_links.txt").read_text()
    captured = capsys.readouterr()
    assert "private" not in payload + text + captured.out + captured.err
    assert "Couples filing together" in text
    report = json.loads(payload)
    off, on = report["off"], report["on"]
    assert off["children"]["national"][0]["claimant"] == "reference_or_spouse"
    assert on["children"]["by_state"] == [
        {
            "state": "06",
            "age": "under_15",
            "claimant": "own_parent",
            "records": 1,
            "weighted": 18,
        }
    ]
    assert off["couples_filing_together"]["weighted"] == 0
    assert on["couples_filing_together"] == {"records": 1, "weighted": 12}
    assert {
        (row["state"], row["status"], row["children"]): row["weighted"]
        for row in on["units"]["by_state"]
    } == {("06", "JOINT", 1): 12, ("06", "SINGLE", 0): 12, ("25", "SINGLE", 0): 21}


def test_scope_check_ignores_dense_ids_and_rejects_unrelated_changes():
    before = pd.DataFrame(
        {
            "unit": [1, 1, 2],
            "head": [1, 1, 3],
            "spouse": 0,
            "role": ["HEAD", "DEPENDENT", "HEAD"],
            "status": ["HEAD_OF_HOUSEHOLD", "HEAD_OF_HOUSEHOLD", "SINGLE"],
            "related": True,
            "size": [2, 2, 1],
        }
    )
    after = before.assign(unit=[4, 4, 5], linked=[False, True, False])
    tool._check_scope(before, after)
    after.loc[2, "head"] = 1
    with pytest.raises(ValueError, match="outside affected units"):
        tool._check_scope(before, after)

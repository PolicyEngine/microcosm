"""Load the pinned SCF 2022 summary extract with every balance-sheet dollar column in 2022 dollars."""

import pandas as pd

from microcosm.build.us_runtime.scf_wealth import (
    SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR as F,
)
from microcosm.build.us_runtime.scf_wealth import (
    SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS as CONVERTED,
)
from microcosm.build.us_runtime.scf_wealth import (
    SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256 as SHA,
)
from microcosm.build.us_runtime.scf_wealth import read_scf_2022_summary_extract

PATH = "/Users/maxghenis/.cache/microcosm/scf/ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a/rscfp2022.dta"
BALANCE = [
    "asset",
    "fin",
    "nfin",
    "debt",
    "networth",
    "liq",
    "cds",
    "nmmf",
    "stocks",
    "bond",
    "retqliq",
    "savbnd",
    "cashli",
    "othma",
    "othfin",
    "vehic",
    "houses",
    "oresre",
    "nnresre",
    "bus",
    "othnfin",
    "mrthel",
    "nh_mort",
    "heloc",
    "resdbt",
    "othloc",
    "ccbal",
    "install",
    "veh_inst",
    "edn_inst",
    "oth_inst",
    "odebt",
    "homeeq",
    "actbus",
    "nonactbus",
    "farmbus",
    "bussefarminc",
    "income",
    "wageinc",
    "intdivinc",
    "ssretinc",
    "kginc",
    "transfothinc",
    "pensinc",
    "checking",
    "saving",
    "mma",
    "call",
    "prepaid",
]


def load(path=PATH):
    raw = read_scf_2022_summary_extract(path, expected_member_sha256=SHA)
    assert (
        raw.attrs["scf_2022_summary_extract"]["dollars"]
        == "2025_dollars_converted_to_2022_dollars"
    )
    for c in BALANCE:
        if c in raw.columns and c not in CONVERTED:
            raw[c] = pd.to_numeric(raw[c], errors="coerce") / F
    return raw

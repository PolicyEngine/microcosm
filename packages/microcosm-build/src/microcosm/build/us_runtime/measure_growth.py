"""Matched all-return observations from the two IRS week 47 tables."""

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from types import MappingProxyType

RESOURCE = "us/soi_measure_growth.json"
_SHA256 = "c873366ecc1b7065474d8683d04959746776e4e9041ee1c3bde9bfad80fe8283"
_MEASURES = {"ctc_amount", "ctc_claims", "actc_amount", "actc_claims"}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"{RESOURCE}: duplicate key {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True, init=False)
class MeasureGrowth:
    sha256: str
    factors: MappingProxyType

    def __init__(self, data: bytes):
        table = json.loads(data, object_pairs_hook=_unique)
        if not isinstance(table, dict) or not isinstance(table.get("measures"), dict):
            raise ValueError(f"{RESOURCE}: missing measures")
        rows = table["measures"]
        if rows.keys() != _MEASURES:
            raise ValueError(f"{RESOURCE}: expected {sorted(_MEASURES)}")
        factors = {}
        for measure, row in rows.items():
            if not isinstance(row, dict) or row.keys() != {"line", "2023", "2024"}:
                raise ValueError(
                    f"{measure}: expected IRS line and years 2023 and 2024"
                )
            for year in ("2023", "2024"):
                value = row[year]
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{measure}: expected positive integer for {year}")
            factors[measure] = row["2024"] / row["2023"]
        object.__setattr__(self, "sha256", hashlib.sha256(data).hexdigest())
        object.__setattr__(self, "factors", MappingProxyType(factors))

    def record(self):
        return {
            "name": "child-tax-credit",
            "file": RESOURCE,
            "sha256": self.sha256,
            "factors": dict(self.factors),
            "method": (
                "Each child credit amount and claim count uses its own national "
                "IRS SOI week 47 ratio (2024 divided by 2023) across all areas. "
                "Local differences in growth are unobserved."
            ),
        }


def load_measure_growth() -> MeasureGrowth:
    data = files("microcosm.build.us_runtime.data").joinpath(RESOURCE).read_bytes()
    growth = MeasureGrowth(data)
    if growth.sha256 != _SHA256:
        raise ValueError(
            f"{RESOURCE}: values or provenance differ from reviewed IRS data"
        )
    return growth

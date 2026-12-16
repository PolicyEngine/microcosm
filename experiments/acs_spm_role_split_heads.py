#!/usr/bin/env python3
"""Who heads a one-person ASEC SPM unit, with aggregate counts only.

The ACS local lane gives each adult roommate and other nonrelative an SPM unit
of their own (microcosm#1023), and ``with_acs_spm_independence_role`` gives
each split-off person the role as their unit's head: the ASEC rule's
``SPM_HEAD`` branch, which reads no age. This script measures that premise on
the pinned Census ASEC person files:

1. ``one_person_spm_units``: whether the only member of every one-person SPM
   unit is its ``SPM_HEAD``, whether the ASEC rule holds for them, and whether
   Census counts a 15-to-17-year-old alone in a unit as one adult and no child
   (``SPM_NUMADULTS`` 1, ``SPM_NUMKIDS`` 0).
2. ``split_off_analog``: the same counts for the split's analog, a one-person
   SPM unit in a household of several SPM units whose person is not the
   household's reference person (``A_EXPRRP`` other than 1 or 2).

Every input is verified against its pin before it is read. The receipt holds
aggregate counts only, never a record: a count of one or two is published as
``"<3"``, and a total over such a count is withheld.

    .venv/bin/python experiments/acs_spm_role_split_heads.py \\
        --income-years 2022 2023 2024 \\
        --out experiments/acs-spm-role-split-heads-receipt.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.us_runtime.education_assistance_source import (
    fetch_asec_education_assistance_source,
)
from microcosm.build.us_runtime.spm_role_source import (
    ASEC_SPM_ROLE_SOURCES,
    SPM_ROLE_RULE,
    independent_minor_role,
)

_COLUMNS = (
    "PH_SEQ",
    "SPM_ID",
    "SPM_HEAD",
    "A_FAMTYP",
    "A_FAMREL",
    "A_EXPRRP",
    "A_AGE",
    "SPM_NUMADULTS",
    "SPM_NUMKIDS",
)
#: CPS ``A_EXPRRP``: 1/2 reference person (with/without relatives).
_REFERENCE = (1, 2)
_WITHHELD = "<3"
_SPLIT_OFF_ANALOG = (
    "one-person SPM units in a household of several SPM units whose person is "
    "not the household's reference person (A_EXPRRP other than 1 or 2)"
)


def _counts(
    members: pd.Series,
    *,
    head: pd.Series,
    rule: pd.Series,
    teen: pd.Series,
    one_census_adult: pd.Series,
) -> dict[str, int]:
    return {
        "units": int(members.sum()),
        "not_headed_by_their_person": int((members & ~head).sum()),
        "asec_rule_false": int((members & ~rule).sum()),
        "aged_15_to_17": int((members & teen).sum()),
        "aged_15_to_17_not_one_census_adult": int(
            (members & teen & ~one_census_adult).sum()
        ),
    }


def measure_asec(income_year: int) -> dict[str, Any]:
    """Raw aggregate counts for one pinned vintage (before any withholding)."""

    path = fetch_asec_education_assistance_source(income_year)
    person = pd.read_csv(path, usecols=list(_COLUMNS))
    rule = pd.Series(independent_minor_role(person).astype(bool), index=person.index)
    head = person["SPM_HEAD"].eq(1)
    one_person = person.groupby("SPM_ID")["SPM_ID"].transform("size").eq(1)
    several = person.groupby("PH_SEQ")["SPM_ID"].transform("nunique").gt(1)
    split_off = one_person & several & ~person["A_EXPRRP"].isin(_REFERENCE)
    common = {
        "head": head,
        "rule": rule,
        "teen": person["A_AGE"].between(15, 17),
        "one_census_adult": person["SPM_NUMADULTS"].eq(1) & person["SPM_NUMKIDS"].eq(0),
    }
    return {
        "persons": int(len(person)),
        "one_person_spm_units": _counts(one_person, **common),
        "split_off_analog": _counts(split_off, **common),
    }


def _published(count: int) -> int | str:
    return _WITHHELD if 0 < count < 3 else count


def _publishable(measured: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (
            {name: _published(count) for name, count in value.items()}
            if isinstance(value, dict)
            else _published(value)
        )
        for key, value in measured.items()
    }


def _totals(measured: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Sums over vintages; a total over a withheld count is withheld too."""

    def total(values: list[int]) -> int | str:
        if any(0 < value < 3 for value in values):
            return "withheld"
        return _published(sum(values))

    vintages = list(measured.values())
    return {
        key: (
            {
                name: total([vintage[key][name] for vintage in vintages])
                for name in value
            }
            if isinstance(value, dict)
            else total([vintage[key] for vintage in vintages])
        )
        for key, value in vintages[0].items()
    }


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--income-years",
        type=int,
        nargs="+",
        required=True,
        choices=sorted(ASEC_SPM_ROLE_SOURCES),
        help="Pinned ASEC income years to measure (a missing file is downloaded).",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    years = sorted(set(args.income_years))
    measured = {year: measure_asec(year) for year in years}
    receipt = {
        "artifact_kind": "acs_spm_role_split_heads_validation",
        "code_commit": _git_head(),
        "asec_rule": SPM_ROLE_RULE,
        "split_off_analog": _SPLIT_OFF_ANALOG,
        "disclosure": (
            "aggregate counts only; a count of one or two is published as "
            f"{_WITHHELD!r} and a total over one is withheld"
        ),
        "pinned_income_years_not_measured": [
            year for year in sorted(ASEC_SPM_ROLE_SOURCES) if year not in measured
        ],
        "asec": [
            {
                "income_year": year,
                "source": {
                    "csv_sha256": ASEC_SPM_ROLE_SOURCES[year].csv_sha256,
                    "archive_sha256": ASEC_SPM_ROLE_SOURCES[year].archive_sha256,
                    "official_archive_url": ASEC_SPM_ROLE_SOURCES[
                        year
                    ].official_archive_url,
                },
                **_publishable(measured[year]),
            }
            for year in years
        ],
        "totals": _totals(measured),
    }
    args.out.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

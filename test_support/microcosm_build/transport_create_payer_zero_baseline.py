"""Frozen profiled CREATE baselines: donor-profile version 3 on a payer-zero donor.

Each pair runs one CREATE kernel version with a donor-profile version 3
document that selects one value of ``zero_rent_in_rented_tenure``:
``transport.create@1`` and ``transport.create@2``, each with ``keep_zero``
and with ``draw_from_paying_renters``. Every pair reads one purpose-built
synthetic donor (:func:`add_payer_zero_households`), large enough to exercise
the fill's pool index, which the six-person toy donor is not:

- 24 renters who pay a positive rent, with tied amounts, in both staged
  rented tenures;
- 34 renters with zero rent, in both staged rented tenures;
- 3 renters whose SPM unit says owner: two with zero rent, which the fill
  leaves at zero and counts as excluded, and one with a positive rent, which
  joins the pool;
- 5 owners with a mortgage, 2 outright owners and 2 rent-free households,
  some carrying a rent or mortgage interest that ``tenure_wins`` zeroes.

Half the households have structural ids above 2**53. Every household is a
support copy of one of the two toy households in the frame package's
synthetic donor: it keeps that household's channel and its persons keep
every lineage and source id, as support clones do, while the structural
household, person and SPM unit ids are new. Most copies keep only the
reference person; six keep all three persons, and two of those split into
two SPM units that differ in assistance.

:func:`pair_run` returns the canonical bytes of CREATE's frame and receipt,
whose ``donor_profile`` entry is the profile's record, ``payer_zeros`` and
its ``fill_map_sha256`` included. The committed fixtures under
``packages/microcosm-build/tests/fixtures/transport_create_profiled_baseline/``
were captured after donor-profile version 3 landed and are pinned forward:
any later change to the fill, its record or its digest shows as a byte
difference. The files use the token encoding of
:mod:`test_support.microcosm_build.transport_create_profiled_baseline`, whose
:func:`~test_support.microcosm_build.transport_create_profiled_baseline.decode`
puts the lineage column's name and the run's donor and document digests back.

Write the files with::

    python -m test_support.microcosm_build.transport_create_payer_zero_baseline <directory>
"""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

import pandas as pd

from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.transport_create_baseline import (
    frame_document,
    run_create,
)
from test_support.microcosm_build.transport_create_profiled_baseline import (
    CHOICES,
    DOCUMENT_TOKEN,
    DONOR_TOKEN,
    LINEAGE_TOKEN,
    TIME_PERIOD,
    decode,
    encode,
    lineage_values,
)

#: The version 3 choice field, written out so the fixtures pin its spelling.
RENT_ZERO_FIELD = "zero_rent_in_rented_tenure"
KEEP_ZERO = "keep_zero"
FILL = "draw_from_paying_renters"

#: Each pair's CREATE kernel and ``zero_rent_in_rented_tenure`` value, in
#: capture order. Every pair reads a donor-profile version 3 document.
PAIRS: Mapping[str, tuple[str, str]] = {
    "create1_profile3_keep_zero": ("transport.create@1", KEEP_ZERO),
    "create1_profile3_fill": ("transport.create@1", FILL),
    "create2_profile3_keep_zero": ("transport.create@2", KEEP_ZERO),
    "create2_profile3_fill": ("transport.create@2", FILL),
}

#: ``H_TENURE`` for each ``tenure_type`` label.
H_TENURE = {"OWNED_WITH_MORTGAGE": 1, "RENTED": 2, "NONE": 3}

#: The positive rents of the paying renters, in household order. 812.5,
#: 975.0 and 1234.56 repeat, so the pool has ties that its id order breaks.
PAYING_RENTS = (
    812.5,
    1234.56,
    975.0,
    1234.56,
    640.25,
    2100.0,
    812.5,
    1500.1,
    333.33,
    975.0,
    1820.75,
    1234.56,
    450.0,
    2750.4,
    812.5,
    1100.01,
    690.9,
    1999.99,
    975.0,
    525.5,
    3010.0,
    1234.56,
    760.0,
    1410.3,
)


def _households() -> tuple[tuple, ...]:
    """One row per household, in raw household order.

    Each row is (template household, persons kept, ``tenure_type``, SPM unit
    tenure, each SPM unit's assistance, rent, mortgage interest). A template
    of 101 or 202 names the toy household the row copies; one person keeps
    the reference person only, three keep the whole household.
    """
    rows = []
    for n, rent in enumerate(PAYING_RENTS):
        template = 202 if n % 3 == 1 else 101
        size = 3 if n in (3, 10, 17) else 1
        assisted = (False, True) if n in (3, 10) else (n % 2 == 1,)
        rows.append((template, size, "RENTED", "RENTER", assisted, rent, 0.0))
    for n in range(34):
        template = 101 if n % 3 == 1 else 202
        size = 3 if n in (5, 20) else 1
        interest = 64.5 if n % 11 == 4 else 0.0
        rows.append((template, size, "RENTED", "RENTER", (n % 2 == 0,), 0.0, interest))
    rows += [
        (101, 1, "RENTED", "OWNER_WITHOUT_MORTGAGE", (False,), 0.0, 0.0),
        (202, 1, "RENTED", "OWNER_WITH_MORTGAGE", (True,), 0.0, 210.0),
        (101, 1, "RENTED", "OWNER_WITHOUT_MORTGAGE", (False,), 1234.56, 0.0),
        (101, 3, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", (False,), 0.0, 5200.0),
        (202, 1, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", (False,), 600.0, 0.0),
        (101, 1, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", (True,), 0.0, 8100.5),
        (202, 1, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", (False,), 0.0, 3333.25),
        (101, 1, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", (False,), 0.0, 0.0),
        (202, 1, "OWNED_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE", (False,), 0.0, 0.0),
        (101, 1, "OWNED_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE", (False,), 0.0, 950.0),
        (202, 1, "NONE", "RENTER", (False,), 0.0, 0.0),
        (101, 1, "NONE", "OWNER_WITHOUT_MORTGAGE", (True,), 420.0, 0.0),
    ]
    return tuple(rows)


#: The donor's households; see :func:`_households`.
HOUSEHOLDS = _households()


def household_id(n: int) -> int:
    """Household ``n``'s structural id: even rows below 2**53, odd rows above."""
    return 700 + 11 * n if n % 2 == 0 else 2**53 + 5 + 11 * n


def add_payer_zero_households(tables: dict[str, pd.DataFrame]) -> None:
    """Replace the toy donor's tables with :data:`HOUSEHOLDS`.

    Every column of a copied household or person comes from its template
    except the structural ids, the SPM unit, the two amounts (written on the
    reference person, so each household's sum is the amount exactly) and the
    profile answers. A one-person copy drops its spouse pointer. Design
    weights cycle through 0.5, 1, 2, 3 and 4.5, so weighted and unweighted
    sums differ. Households are written in ascending id order, as a frame's
    group tables must be, and person ids ascend with them, all above 2**53.
    """
    person, household = tables["person"], tables["household"]
    persons, households, units = [], [], []
    next_person = 2**53 + 100_000
    for n in sorted(range(len(HOUSEHOLDS)), key=household_id):
        template, size, label, spm_tenure, assisted, rent, interest = HOUSEHOLDS[n]
        h = household_id(n)
        members = person.loc[person["person_household_id"] == template].copy()
        members = members.iloc[:size].reset_index(drop=True)
        members["person_id"] = range(next_person, next_person + size)
        next_person += size
        members["person_household_id"] = h
        unit_ids = [10 * n + u + 1 for u in range(len(assisted))]
        members["person_spm_unit_id"] = [
            unit_ids[min(j, len(unit_ids) - 1)] for j in range(size)
        ]
        members["pre_subsidy_rent"] = [rent] + [0.0] * (size - 1)
        members["home_mortgage_interest"] = [interest] + [0.0] * (size - 1)
        if size == 1:
            members["A_SPOUSE"] = 0
            members["A_MARITL"] = [7, 5, 4, 6][n % 4]
            student = n % 5 == 2
            members["A_ENRLW"] = 1.0 if student else 2.0
            members["A_FTPT"] = 1.0 if student else 0.0
        else:
            members["A_MARITL"] = [1, 1, 7]
            members["A_ENRLW"] = [2.0, 1.0, 1.0]
            members["A_FTPT"] = [0.0, 1.0, 2.0]
        persons.append(members)
        copy = household.loc[household["household_id"] == template].copy()
        copy["household_id"] = h
        copy["household_weight"] = [0.5, 1.0, 2.0, 3.0, 4.5][n % 5]
        copy["tenure_type"] = label
        copy["H_TENURE"] = H_TENURE[label]
        households.append(copy)
        units += [
            {
                "spm_unit_id": unit,
                "spm_unit_tenure_type": spm_tenure,
                "receives_housing_assistance": flag,
            }
            for unit, flag in zip(unit_ids, assisted, strict=True)
        ]
    tables["person"] = pd.concat(persons, ignore_index=True)
    tables["household"] = pd.concat(households, ignore_index=True)
    tables["spm_unit"] = pd.DataFrame(units)


def profile_text(donor_sha256: str, value: str) -> str:
    """The version 3 document as composition hands it to CREATE."""
    from microcosm.frame.transport import DONOR_PROFILE_FORMAT

    return canonical_json(
        {
            "format": DONOR_PROFILE_FORMAT,
            "profile": "populace-us-cps-asec",
            "version": 3,
            "donor_sha256": donor_sha256,
            "choices": {**CHOICES, RENT_ZERO_FIELD: value},
        }
    ).decode("utf-8")


def create_inputs(root: Path, kernel: str):
    """Write the donor under ``root``; return its sources and CREATE params.

    ``transport.create@2`` adds the declared unit rule, as for the version 1
    and 2 pairs.
    """
    from microcosm.frame.unit_construction import MultiUnitRule
    from test_support.microcosm_build.transport_graph import canonical_text
    from test_support.microcosm_build.transport_population import (
        UNIT_RULE,
        create_params,
        digest,
        write_population_sources,
    )

    sources = write_population_sources(
        root, edit_tables=add_payer_zero_households, time_period=TIME_PERIOD
    )
    params = create_params(sources)
    if kernel == "transport.create@2":
        declaration = MultiUnitRule.from_benefit_unit(UNIT_RULE).to_dict()
        params = {
            **params,
            "unit_rule": canonical_text(declaration),
            "unit_rule_sha256": digest(declaration),
        }
    return sources, params


def pair_run(root: Path, name: str) -> tuple[bytes, dict[str, str]]:
    """One pair's canonical bytes, and the value each token stands for in them.

    The donor is written under ``root``. The donor and document digests are
    read from that donor file and the document text, not from CREATE.
    """
    from test_support.microcosm_build.transport_population import donor_pin

    kernel, value = PAIRS[name]
    sources, params = create_inputs(root / name, kernel)
    donor_sha256 = donor_pin(sources.donor)["sha256"]
    text = profile_text(donor_sha256, value)
    params["donor_profile"] = text
    result = run_create(
        kernel, params, {"donor": sources.donor, "facts": sources.facts}
    )
    payload = canonical_json(
        {
            "scenario": name,
            "create": {
                "kernel": kernel,
                "frame": frame_document(result.frame),
                "receipt": result.receipt,
            },
        }
    )
    return payload, {
        LINEAGE_TOKEN: lineage_values()[LINEAGE_TOKEN],
        DONOR_TOKEN: donor_sha256,
        DOCUMENT_TOKEN: sha256(text.encode("utf-8")).hexdigest(),
    }


def write_fixtures(directory: Path) -> dict[str, dict[str, str]]:
    """Write every pair's fixture file; return each file's two SHA-256 digests.

    ``file`` digests the bytes on disk and ``lineage_restored`` the same bytes
    with only the lineage column's name put back.
    """
    directory.mkdir(parents=True, exist_ok=True)
    digests = {}
    with tempfile.TemporaryDirectory() as temporary:
        for name in PAIRS:
            stored = encode(*pair_run(Path(temporary), name))
            (directory / f"{name}.json").write_bytes(stored)
            digests[name] = {
                "file": sha256(stored).hexdigest(),
                "lineage_restored": sha256(
                    decode(stored, lineage_values())
                ).hexdigest(),
            }
    return digests


if __name__ == "__main__":  # pragma: no cover - fixture capture entry point
    for pair, values in write_fixtures(Path(sys.argv[1])).items():
        print(f"{pair} file={values['file']} restored={values['lineage_restored']}")

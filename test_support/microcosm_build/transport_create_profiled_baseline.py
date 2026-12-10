"""Frozen profiled CREATE baselines: donor-profile versions 1 and 2.

Each pair runs one CREATE kernel version with one donor-profile version on a
synthetic toy donor: ``transport.create@1`` and ``transport.create@2``, each
with profile versions 1 and 2. The version 1 pairs read the six-person toy
donor with the profile answers (:func:`add_profile_columns`); the version 2
pairs read the same donor plus the school column (:func:`add_school_columns`).
:func:`pair_run` returns the canonical bytes of CREATE's frame and receipt,
whose ``donor_profile`` entry is the profile's record.

The committed fixtures under
``packages/microcosm-build/tests/fixtures/transport_create_profiled_baseline/``
were captured at the commit their provenance file names, before a donor
profile version 3 existed, so a test that recomputes them shows that versions
1 and 2 still give the same bytes. Each file holds those bytes with three
values written as tokens, and :func:`decode` puts them back:

- :data:`LINEAGE_TOKEN`: the lineage column's name, read from the constant in
  :mod:`microcosm.frame.concepts` that defines it, so the files name that
  column only through that constant;
- :data:`DONOR_TOKEN` and :data:`DOCUMENT_TOKEN`: the SHA-256 of the donor file
  and of the profile document, which the record repeats. The toy donor's HDF5
  bytes differ from one write to the next, so these two digests differ on
  every run; :func:`pair_run` computes them from the run's own donor file and
  document text, without the reader.

Write the files with::

    python -m test_support.microcosm_build.transport_create_profiled_baseline <directory>

The no-profile capture module, whose digest its own provenance pins, is left
as it is: this module carries its own copy of the school-column edit and of
the profile choices.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

import pandas as pd

from microcosm.frame.concepts import SOURCE_HOUSEHOLD_ID_COLUMN as _LINEAGE_COLUMN
from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.transport_create_baseline import (
    add_profile_columns,
    frame_document,
    run_create,
)

#: Each pair's CREATE kernel and donor-profile version, in capture order.
#: ``transport.create@1`` with version 1 is NZ's pairing; ``transport.create@2``
#: with version 1 and then version 2 is Belgium's.
PAIRS: Mapping[str, tuple[str, int]] = {
    "create1_profile1": ("transport.create@1", 1),
    "create2_profile1": ("transport.create@2", 1),
    "create2_profile2": ("transport.create@2", 2),
    "create1_profile2": ("transport.create@1", 2),
}

#: The choices every pair's document selects.
CHOICES: Mapping[str, str] = {
    "assisted_renter_tenure": "rented_public_authority",
    "blank_full_time_study": "read_false",
    "housing_cost_contradicting_tenure": "tenure_wins",
}

#: The choices a version 2 document adds.
SCHOOL_CHOICES: Mapping[str, str] = {
    "school_enrollment_college": "tertiary",
    "school_enrollment_high_school": "upper_secondary",
    "school_enrollment_under_16": "assumed_universal_schooling",
}

#: The tokens a fixture file holds in place of the lineage column's name, the
#: donor file's SHA-256 and the profile document's SHA-256.
LINEAGE_TOKEN = "@lineage-column@"
DONOR_TOKEN = "@donor-sha256@"
DOCUMENT_TOKEN = "@document-sha256@"

#: The donor's time period, written as the exporter's ``_time_period`` table.
TIME_PERIOD = 2024


def add_school_columns(tables: dict[str, pd.DataFrame]) -> None:
    """The toy donor's profile answers plus ``A_HSCOL``.

    By age: 40 and 45 code 0, 38 code 2 (the full-time student), 10 code 1
    (replaced by the age rule), 42 and 12 code 0.
    """
    add_profile_columns(tables)
    tables["person"]["A_HSCOL"] = [0, 2, 1, 0, 0, 0]


def profile_text(donor_sha256: str, version: int) -> str:
    """The document as composition hands it to CREATE: canonical JSON text."""
    from microcosm.frame.transport import DONOR_PROFILE_FORMAT

    return canonical_json(
        {
            "format": DONOR_PROFILE_FORMAT,
            "profile": "populace-us-cps-asec",
            "version": version,
            "donor_sha256": donor_sha256,
            "choices": {**CHOICES, **(SCHOOL_CHOICES if version == 2 else {})},
        }
    ).decode("utf-8")


def pair_run(root: Path, name: str) -> tuple[bytes, dict[str, str]]:
    """One pair's canonical bytes, and the value each token stands for in them.

    The donor is written under ``root``. The donor and document digests are
    read from that donor file and the document text, not from CREATE.
    """
    from microcosm.frame.unit_construction import MultiUnitRule
    from test_support.microcosm_build.transport_graph import canonical_text
    from test_support.microcosm_build.transport_population import (
        UNIT_RULE,
        create_params,
        digest,
        donor_pin,
        write_population_sources,
    )

    kernel, version = PAIRS[name]
    sources = write_population_sources(
        root / name,
        edit_tables=add_profile_columns if version == 1 else add_school_columns,
        time_period=TIME_PERIOD,
    )
    params = create_params(sources)
    if kernel == "transport.create@2":
        declaration = MultiUnitRule.from_benefit_unit(UNIT_RULE).to_dict()
        params = {
            **params,
            "unit_rule": canonical_text(declaration),
            "unit_rule_sha256": digest(declaration),
        }
    donor_sha256 = donor_pin(sources.donor)["sha256"]
    text = profile_text(donor_sha256, version)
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
        LINEAGE_TOKEN: _LINEAGE_COLUMN,
        DONOR_TOKEN: donor_sha256,
        DOCUMENT_TOKEN: sha256(text.encode("utf-8")).hexdigest(),
    }


def lineage_values() -> dict[str, str]:
    """The one token whose value is the same on every run."""
    return {LINEAGE_TOKEN: _LINEAGE_COLUMN}


def decode(stored: bytes, values: Mapping[str, str]) -> bytes:
    """``stored`` with each token in ``values`` replaced by its value."""
    for token, value in values.items():
        stored = stored.replace(token.encode("utf-8"), value.encode("utf-8"))
    return stored


def encode(payload: bytes, values: Mapping[str, str]) -> bytes:
    """The bytes a fixture file holds; refuses unless :func:`decode` inverts it."""
    stored = payload
    for token, value in values.items():
        if token.encode("utf-8") in payload:
            raise ValueError(f"The payload already holds the token {token}.")
        if value.encode("utf-8") not in payload:
            raise ValueError(f"The payload never holds the value of {token}.")
        stored = stored.replace(value.encode("utf-8"), token.encode("utf-8"))
    if decode(stored, values) != payload:
        raise ValueError("The tokens do not round-trip on this payload.")
    if canonical_json(json.loads(stored)) != stored:
        raise ValueError("The substituted payload is not canonical JSON.")
    return stored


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

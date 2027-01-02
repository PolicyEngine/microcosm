"""A frozen CREATE baseline under New Zealand's own packaged parameters.

:func:`nz_run` resolves the packaged New Zealand graph's CREATE node, so its
kernel, unit rule, donor-profile choices, seed stream and weight initialization
are the ones New Zealand builds with. Only what names real bytes changes: the
donor pin, the profile document's donor digest and the population fact (with
its toy country code) point to synthetic toy sources. The toy donor also carries the raw survey columns
donor-profile versions 2 and 4 read and four US benefit columns, all of which
New Zealand's version 1 profile must ignore.

The committed fixture was captured at the commit its provenance file names,
before donor-profile version 4 existed. It holds every column of every table,
the weights, strata, metadata and receipt. The donor, document and lineage
values are tokens, as in :mod:`.transport_create_profiled_baseline`. Write it
with::

    python -m test_support.microcosm_build.transport_create_nz_baseline <directory>
"""

from __future__ import annotations

import json
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

import pandas as pd

from microcosm.graph.canonical import canonical_json
from test_support.microcosm_build.transport_create_baseline import (
    frame_document,
    run_create,
)
from test_support.microcosm_build.transport_create_profiled_baseline import (
    DOCUMENT_TOKEN,
    DONOR_TOKEN,
    LINEAGE_TOKEN,
    TIME_PERIOD,
    add_school_columns,
    encode,
    lineage_values,
)

FILE_NAME = "nz_create.json"


def add_job_search_columns(tables: dict[str, pd.DataFrame]) -> None:
    """The toy donor's profile answers plus the raw job-search columns and US
    benefit columns, for the six-person synthetic donor."""
    add_school_columns(tables)
    person = tables["person"]
    person["LKWEEKS"] = [-1, 0, -1, 12, 52, 0]
    person["PEMLR"] = [1, 2, 0, 3, 4, 7]
    person["HRSWK"] = [40, 20, 0, 35, 0, 0]
    person["weekly_hours_worked_before_lsr"] = [40.0, 20.0, 0.0, 35.0, 0.0, 0.0]
    person["UC_VAL"] = [0, 0, 0, 5200, 0, 0]
    person["weeks_unemployed"] = [0.0, 0.0, 0.0, 12.0, 30.0, 0.0]
    person["unemployment_compensation"] = [0.0, 0.0, 0.0, 5200.0, 900.0, 0.0]
    person["ssi_reported"] = [0.0, 0.0, 0.0, 0.0, 800.0, 0.0]


def nz_run(root: Path) -> tuple[bytes, dict[str, str]]:
    """New Zealand's CREATE on the toy donor, and each token's value."""
    from microcosm.build.transport.compose import (
        load_transport_spec,
        skeleton_create_declaration,
    )
    from test_support.microcosm_build.transport_graph import COUNTRY
    from test_support.microcosm_build.transport_population import (
        MASS_DOCUMENT,
        digest,
        donor_pin,
        write_population_sources,
    )

    declaration = skeleton_create_declaration(load_transport_spec("nz"))
    sources = write_population_sources(
        root, edit_tables=add_job_search_columns, time_period=TIME_PERIOD
    )
    pin = donor_pin(sources.donor)
    params = dict(declaration.params)
    # The feed pin describes the real facts file, not the toy one.
    params.pop("chronicle_feed_pin", None)
    profile = {
        **json.loads(params["donor_profile"]),
        "donor_sha256": pin["sha256"],
    }
    text = canonical_json(profile).decode("utf-8")
    params.update(
        country=COUNTRY,
        donor_sha256=pin["sha256"],
        donor_size=pin["size"],
        donor_pin_sha256=digest(pin),
        donor_profile=text,
        mass_reference=canonical_json(MASS_DOCUMENT).decode("utf-8"),
        mass_reference_sha256=digest(MASS_DOCUMENT),
    )
    result = run_create(
        declaration.kernel,
        params,
        {
            params["donor_source"]: sources.donor,
            params["facts_source"]: sources.facts,
        },
        node_id=declaration.id,
    )
    payload = canonical_json(
        {
            "kernel": declaration.kernel,
            "frame": frame_document(result.frame),
            "receipt": result.receipt,
        }
    )
    return payload, {
        **lineage_values(),
        DONOR_TOKEN: pin["sha256"],
        DOCUMENT_TOKEN: sha256(text.encode("utf-8")).hexdigest(),
    }


def write_fixture(directory: Path) -> str:
    """Write the fixture file and return the SHA-256 of its bytes."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        stored = encode(*nz_run(Path(temporary)))
    assert LINEAGE_TOKEN.encode() in stored
    (directory / FILE_NAME).write_bytes(stored)
    return sha256(stored).hexdigest()


if __name__ == "__main__":  # pragma: no cover - fixture capture entry point
    print(write_fixture(Path(sys.argv[1])))

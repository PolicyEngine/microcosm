"""Check a published US donor H5 for the microcosm#1178 Social Security erasure.

Runs :func:`us_social_security_erasure_check` on a published release H5
(pandas HDFStore tables, as ``populace_us_2024.h5``). The file passes the
central deny-list refusal first, the check reads only the columns it needs and
the household weights, and the file's SHA-256 must not change across the read.
The fiscal release's target cache file holds target rows and weights but no
person table, so the check reads release H5s only.

The JSON holds counts and weighted totals only. The exit status is 0 when the
check passes and 1 when it fails or reads inconclusive, so a script can gate on
it. Add a donor's release id to the ACS-local release tool's
``DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE`` only after this check passes on the
published H5 itself.

    uv run python tools/check_us_donor_social_security.py populace_us_2024.h5 \
        --out donor-social-security.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.h5_io import (
    assert_h5_unchanged,
    refuse_denied_pool_h5,
)
from microcosm.build.us_runtime.social_security_erasure_check import (
    US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS,
    us_social_security_erasure_check,
)
from microcosm.build.us_runtime.support_provenance import (
    support_channel_column,
    support_clone_index_column,
)

_CONSUMER = "check_us_donor_social_security"
_OPTIONAL_PERSON_COLUMNS = (
    support_channel_column("person"),
    support_clone_index_column("person"),
    "age",
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("source", type=Path, help="published release H5")
    parser.add_argument("--out", type=Path, help="write the JSON payload here")
    parser.add_argument(
        "--label", help="a name for the source in the payload, such as its release id"
    )
    args = parser.parse_args(argv)

    person, weights, source = _load_release_h5(args.source)
    if args.label:
        source["label"] = args.label

    payload = {"source": source, **us_social_security_erasure_check(person, weights)}
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(_summary_line(payload))
    return 0 if payload["passed"] else 1


def _load_release_h5(path: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    sha256 = refuse_denied_pool_h5(path, consumer=_CONSUMER)
    with pd.HDFStore(path, mode="r") as store:
        available = _hdf_columns(store, "person")
        wanted = [
            *US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS,
            *(c for c in _OPTIONAL_PERSON_COLUMNS if c in available),
        ]
        missing = [
            c for c in US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS if c not in available
        ]
        if missing:
            raise SystemExit(f"{path} has no person column(s) {missing}.")
        person = store.select("person", columns=wanted)
        household = store.select(
            "household", columns=["household_id", "household_weight"]
        )
    assert_h5_unchanged(path, sha256, consumer=_CONSUMER)
    weights = pd.Series(
        household["household_weight"].to_numpy(dtype=np.float64),
        index=household["household_id"].to_numpy(),
    )
    return (
        person,
        weights,
        {
            "path": str(path),
            "kind": "release_h5",
            "sha256": sha256,
            "weights_basis": "the H5's household_weight",
        },
    )


def _hdf_columns(store: pd.HDFStore, key: str) -> list[str]:
    storer = store.get_storer(key)
    if not storer.is_table:
        raise SystemExit(
            f"{key!r} is not stored in table format; cannot select columns."
        )
    return [str(column) for column in storer.attrs.non_index_axes[0][1]]


def _summary_line(payload: dict[str, Any]) -> str:
    puf = payload["by_support_role"]["puf_tax_detail"]
    asec = payload["by_support_role"]["asec"]
    return (
        f"{payload['status'].upper()}: puf_tax_detail "
        f"{puf['erased_reporters']['records']:,} erased of "
        f"{puf['reporters']['records']:,} CPS reporters; asec "
        f"{asec['erased_reporters']['records']:,} of {asec['reporters']['records']:,}"
    )


if __name__ == "__main__":
    raise SystemExit(main())

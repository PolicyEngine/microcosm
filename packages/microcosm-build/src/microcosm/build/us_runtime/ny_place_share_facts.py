"""Read the small pinned DTF feed used by the ACS-local county rung."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

from microcosm.build.us_runtime.chronicle_feed import (
    US_CHRONICLE_NY_PLACE_SHARE_FACTS_SCOPE_RESOURCE,
    USChronicleFeed,
    load_us_chronicle_ny_place_share_facts_pin,
)

NY_PLACE_SHARES_FAMILY = "ny_place_shares"


def load_ny_place_share_facts(path: Path, *, pin: USChronicleFeed | None = None):
    """Check the exact bytes and count before decoding the pinned snapshot."""

    pin = pin or load_us_chronicle_ny_place_share_facts_pin()
    path = path.resolve()
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != pin.facts_sha256:
        raise ValueError(
            f"New York place-share facts {path} SHA-256 is {digest}; "
            f"the pin names {pin.facts_sha256}."
        )
    lines = [line for line in data.splitlines() if line.strip()]
    if len(lines) != pin.fact_row_count:
        raise ValueError(
            f"New York place-share facts {path} has {len(lines)} rows; "
            f"the pin names {pin.fact_row_count}."
        )
    scope = json.loads(
        files("microcosm.build.us")
        .joinpath(US_CHRONICLE_NY_PLACE_SHARE_FACTS_SCOPE_RESOURCE)
        .read_bytes()
    )
    pairs = {
        (pair["record_set_id"], pair["period_type"], pair["period_value"])
        for pair in scope["pairs"]
    }
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            key = (
                row["layout"]["record_set_id"],
                row["period"]["type"],
                str(row["period"]["value"]),
            )
            if key not in pairs:
                raise ValueError(f"outside the pinned scope: {key}")
            if row["schema_version"] not in pin.consumer_fact_schema_versions:
                raise ValueError(f"unpinned row contract: {row['schema_version']}")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"New York place-share facts {path}, row {number}: {error}."
            ) from error
        rows.append(row)
    return rows, {
        "path": str(path),
        "facts_sha256": digest,
        "row_count": len(rows),
        "pin": pin.to_dict(),
    }

"""Read the separately pinned DTF facts for opt-in New York place shares."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

from microcosm.build.us_runtime import chronicle_feed

NY_SCOPE = "chronicle_ny_place_share_facts_scope.json"


def load_us_chronicle_ny_place_share_facts_pin() -> chronicle_feed.USChronicleFeed:
    directory = files("microcosm.build.us")
    subject = "US Chronicle New York place-share facts"
    scope = directory.joinpath(NY_SCOPE).read_bytes()
    pin = chronicle_feed._load_pin(
        directory.joinpath("chronicle_ny_place_share_facts.json").read_bytes(),
        scope="us_ny_place_share_facts",
        scope_resource=NY_SCOPE,
        scope_sha256=hashlib.sha256(scope).hexdigest(),
        subject=subject,
    )
    if not pin.is_bare_feed:
        raise ValueError(f"{subject} must pin a bare facts file.")
    if pin.source_commit != json.loads(scope)["source_commit"]:
        raise ValueError(f"{subject} and scope must name the same commit.")
    return pin


def load_ny_place_share_facts(
    path: Path, *, pin: chronicle_feed.USChronicleFeed | None = None
):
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
    scope = json.loads(files("microcosm.build.us").joinpath(NY_SCOPE).read_bytes())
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

"""New Zealand's two quantile maps on a made-up frame, captured before a change.

:func:`declarations` reads the ``nz.earnings.map`` and ``nz.rent.map`` nodes and
the bands they name from the packaged graph. :func:`outputs` runs each node's
kernel on made-up people, households and band counts. The committed fixture holds
both, so a replay uses the bands of the day it was captured, and a later change of
New Zealand's bands doesn't break it.

The made-up people reach what a small frame easily misses. Several amounts land in
the open top earnings band, whose tail the kernel fits. In every region some
households pay the same rent at different weights. :func:`check_cases` refuses a
capture without both. Every value is stored beside the id that receives it. Person
ids are shuffled and have gaps. Household ids have uneven gaps and must rise,
because a frame refuses unsorted group ids.

Write the fixture and its provenance file together, in a clean checkout of the
commit to compare with, which has no donor profile version 5::

    python -m test_support.microcosm_build.transport_nz_maps_baseline <commit>
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.transport.artifact_types import TARGET_SURFACE_TYPE
from microcosm.build.transport.compose import load_transport_spec, transport_resource
from microcosm.build.transport.population_kernels import TRANSPORT_QUANTILE_MAP
from microcosm.build.transport.quantile_kernels import TRANSPORT_QUANTILE_MAP_V2
from microcosm.build.transport.target_kernels import compile_target_surface
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights
from microcosm.frame.transport import DONOR_PROFILE_CHOICES
from microcosm.graph import ArtifactInput, Node, Owned, Slice
from microcosm.graph.canonical import canonical_json
from microcosm.graph.executor import Population, _project_context
from microcosm.graph.kernel import ArtifactValue, NumericScope
from microcosm.graph.population import dtype_for_token
from test_support.microcosm_build.transport_graph import (
    COUNTRY,
    reference_document,
    reference_row,
    toy_fact,
    write_facts,
)
from test_support.microcosm_build.transport_population import digest
from test_support.paths import REPOSITORY_ROOT

FILE_NAME = "nz_maps.json"
PROVENANCE_NAME = "provenance.json"
MODULE = "test_support/microcosm_build/transport_nz_maps_baseline.py"
DIRECTORY = "packages/microcosm-build/tests/fixtures/transport_nz_maps_baseline"
#: The change that the capture must come before.
CHANGE = ("populace-us-cps-asec", 5)
NODES = ("nz.earnings.map", "nz.rent.map")
KERNELS = {
    kernel.ref: kernel for kernel in (TRANSPORT_QUANTILE_MAP, TRANSPORT_QUANTILE_MAP_V2)
}
#: Made-up rows in the frame: 30 households for each region of the rent map.
SIZE = 510
#: The scale and power of the made-up tail that each entity's band counts follow.
#: The earnings tail leaves about 1.7% of people to the open top band.
TAILS = {"person": (60_000, 1.4), "household": (30_000, 3.0)}


def _resolved(spec: Mapping[str, object], value: object) -> object:
    """One node parameter as a kernel gets it: a resource's part as text."""
    if not isinstance(value, Mapping):
        return value
    if value["encoding"] == "sha256":
        return spec["resource_hashes"][value["resource"]]
    document = transport_resource(spec, value["resource"])
    for step in value["path"]:
        document = document[step]
    if value["encoding"] != "json":
        raise ValueError(f"Unknown encoding {value['encoding']!r}.")
    return canonical_json(document).decode("utf-8")


def declarations() -> dict[str, dict]:
    """Each map node's kernel and parameters, from the packaged graph."""
    spec = load_transport_spec("nz")
    nodes = {
        row["id"]: row for row in transport_resource(spec, "transport_graph")["nodes"]
    }
    return {
        name: {
            "kernel": nodes[name]["kernel"],
            "inputs": nodes[name]["inputs"],
            "params": {
                key: _resolved(spec, value)
                for key, value in nodes[name]["params"].items()
            },
        }
        for name in NODES
    }


def _components(params: Mapping[str, object]) -> list[tuple[str | None, list[dict]]]:
    """Each component's value with its bands; a map without them has one."""
    bands = json.loads(params["bands"])
    if "components" in bands:
        return [(row["value"], row["bands"]) for row in bands["components"]]
    return [(None, bands["bands"])]


def _count(place: int, band: Mapping[str, object], entity: str) -> float:
    """A made-up count: a smooth heavy tail, moved a little by component."""
    scale, power = TAILS[entity]

    def above(amount: float | None) -> float:
        return 0.0 if amount is None else (1 + amount / scale) ** -power

    share = above(band["lower"]) - above(band["upper"])
    return float(1 + round(1e9 * share * (1 + place / 50)))


def _surface(root: Path, name: str, entity: str, params) -> ArtifactValue:
    counts = {
        band["reference"]: _count(place, band, entity)
        for place, (_, bands) in enumerate(_components(params))
        for band in bands
    }
    measure = "person_count" if entity == "person" else "households"
    document = reference_document(
        [reference_row(key, entity=entity, measure=measure) for key in counts]
    )
    facts = write_facts(
        root / f"{name}.jsonl",
        [toy_fact(key, count, entity=entity) for key, count in counts.items()],
    )
    payload, _ = compile_target_surface(
        facts, document, country=COUNTRY, references_sha256=digest(document)
    )
    return ArtifactValue(
        payload=payload,
        type=TARGET_SURFACE_TYPE,
        key="a" * 64,
        producer_key="b" * 64,
        numerics=NumericScope(),
    )


def _frame(regions: list[str]) -> Frame:
    """One person in each household, with zeros and ties in both amounts.

    No column follows the ids: a person lives in a household from another row,
    and neither region nor rent follows the household's place in its table.
    """
    row = np.arange(SIZE, dtype=np.int64)
    household_id = 1000 + np.cumsum(1 + (row * 5) % 4)
    person_id = 5000 + ((row + 1) * 617) % 1511
    pay = ((row * 7919) % 211) * 812.5
    pay[::9] = 0.0
    place = (row * 29) % SIZE
    region, step = place % len(regions), place // len(regions)
    # Eleven rents for 24 paying households in each region, so most are shared.
    rent = np.where(step % 5 == 0, 0.0, (1 + step % 11) * 1300.25)
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": person_id,
                    "person_household_id": household_id[(7 * row + 3) % SIZE],
                    "employment_income": pay,
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": household_id,
                    "rent": rent,
                    "household_region_code": pd.array(
                        [regions[index] for index in region.tolist()],
                        dtype=dtype_for_token("string"),
                    ),
                }
            ),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(1.0 + (row % 13) / 8, WeightKind.DESIGN)},
    )


def _regions(declared: Mapping[str, Mapping]) -> list[str]:
    return [value for value, _ in _components(declared["nz.rent.map"]["params"])]


def outputs(declared: Mapping[str, Mapping]) -> dict[str, dict]:
    """Every value beside its id, and the receipt, of each map; floats in hex."""
    frame = _frame(_regions(declared))
    found = {}
    with tempfile.TemporaryDirectory() as temporary:
        for name, row in declared.items():
            params = row["params"]
            entity, column = params["entity"], params["column"]
            node = Node(
                name,
                row["kernel"],
                inputs=tuple(
                    Slice(item["entity"], tuple(item["columns"]))
                    for item in row["inputs"]
                ),
                outputs=(Owned(entity, column, "float64", rewrite=True),),
                params=dict(params),
                artifact_inputs=(
                    ArtifactInput(
                        "surface", "nz.facts.precal", "surface", TARGET_SURFACE_TYPE
                    ),
                ),
            )
            context = _project_context(
                node,
                Population.from_frame(frame, "nz.central"),
                key="0" * 64,
                sources={},
                tolerances={},
                numerics={},
                artifacts={"surface": _surface(Path(temporary), name, entity, params)},
            )
            result = KERNELS[row["kernel"]].run(context)
            ((key, mapped),) = result.columns.items()
            assert key == (entity, column)
            found[name] = {
                "dtype": str(mapped.dtype),
                "index": {
                    "name": mapped.index.name,
                    "dtype": str(mapped.index.dtype),
                    "ids": mapped.index.tolist(),
                },
                "values": [value.hex() for value in mapped.tolist()],
                "receipt": dict(result.receipt),
            }
    return found


def _mapped(found: Mapping[str, object]) -> pd.Series:
    return pd.Series(
        [float.fromhex(value) for value in found["values"]], index=found["index"]["ids"]
    )


def check_cases(
    declared: Mapping[str, Mapping], found: Mapping[str, Mapping]
) -> dict[str, int]:
    """Refuse outputs that miss the earnings tail or a rent tie in some region.

    Returns how many amounts are in the open top earnings band, and how many
    shared rents the region with the fewest has.
    """
    ((_, bands),) = _components(declared["nz.earnings.map"]["params"])
    top = bands[-1]
    if top["upper"] is not None:
        raise ValueError("The top earnings band is not open.")
    pay = _mapped(found["nz.earnings.map"])
    tail = pay[pay > top["lower"]].nunique()
    if tail < 2:
        raise ValueError(f"Only {tail} amounts reach the open top earnings band.")

    regions = _regions(declared)
    frame = _frame(regions)
    household = frame.table("household")
    table = pd.DataFrame(
        {
            "region": household["household_region_code"].tolist(),
            "before": household["rent"].to_numpy(),
            "weight": frame.weights_for("household").values,
            "after": _mapped(found["nz.rent.map"])
            .loc[household["household_id"].tolist()]
            .to_numpy(),
        }
    )
    groups = table[table["before"] > 0].groupby(["region", "before"])
    # A shared rent with unequal weights: a tie that the weights could break.
    shared = groups["weight"].nunique() > 1
    if (groups["after"].nunique() > 1).any():
        raise ValueError("Households with one rent in one region got two rents.")
    ties = shared.groupby(level="region").sum().reindex(regions, fill_value=0)
    if (ties < 1).any():
        raise ValueError(
            f"No rent is shared at unequal weights in regions "
            f"{ties.index[ties < 1].tolist()}."
        )
    return {"amounts_in_top_band": int(tail), "fewest_shared_rents": int(ties.min())}


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _check_base(commit: str) -> None:
    """Refuse a capture anywhere but on the unchanged ``commit``."""
    head = _git("rev-parse", "HEAD").strip()
    if commit != head:
        raise SystemExit(f"This checkout is at {head}, not at {commit}.")
    if CHANGE in DONOR_PROFILE_CHOICES:
        raise SystemExit(f"{CHANGE} exists here, so this isn't the unchanged base.")
    status = _git("status", "--porcelain", "--untracked-files=all").splitlines()
    others = [
        line
        for line in status
        if line[3:] != MODULE and not line[3:].startswith(f"{DIRECTORY}/")
    ]
    if others:
        raise SystemExit(f"Only this module may differ from the base: {others}")


def provenance(commit: str, stored: bytes, cases: Mapping[str, int]) -> dict:
    """What the provenance file says of a capture whose bytes are ``stored``."""
    return {
        "base_commit": commit,
        "capture_command": "python -m "
        f"{MODULE.removesuffix('.py').replace('/', '.')} {commit}",
        "capture_module": MODULE,
        "capture_module_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "captured": datetime.now(UTC).date().isoformat(),
        "cases": dict(cases),
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "pandas", "pyarrow")},
        },
        "files": {FILE_NAME: sha256(stored).hexdigest()},
        "kind": "transport_nz_maps_baseline",
        "reproduction": "The capture module with this SHA-256, copied to the base "
        "commit and run there, writes the values file byte for byte. After "
        "donor-profile version 5 lands, both quantile maps must still give these "
        "values to these ids.",
        "schema_version": 1,
        "scope": "Every value with its id, and the receipt, of nz.earnings.map and "
        "nz.rent.map, at New Zealand's packaged parameters, on made-up people, "
        "households and band counts.",
    }


def write_fixture(commit: str) -> dict[str, int]:
    """Write both files, or neither, and return what :func:`check_cases` counted."""
    _check_base(commit)
    declared = declarations()
    found = outputs(declared)
    cases = check_cases(declared, found)
    stored = canonical_json({"declarations": declared, "outputs": found})
    text = json.dumps(provenance(commit, stored, cases), indent=2, sort_keys=True)
    directory = REPOSITORY_ROOT / DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    (directory / FILE_NAME).write_bytes(stored)
    (directory / PROVENANCE_NAME).write_text(text + "\n", encoding="utf-8")
    return cases


if __name__ == "__main__":  # pragma: no cover - fixture capture entry point
    print(write_fixture(sys.argv[1]))

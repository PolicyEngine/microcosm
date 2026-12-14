"""Check a US donor for the microcosm#1178 Social Security erasure.

Runs :func:`us_social_security_erasure_check` on either input the ACS-local
donor register needs:

- a published release H5 (pandas HDFStore tables, as
  ``populace_us_2024.h5``): the file passes the central deny-list refusal
  first, the check reads only the columns it needs and the household weights,
  and the file's SHA-256 must not change across the read;
- a fiscal-release target-frame checkpoint (``target_frame_checkpoint.h5``,
  the build's frame before its final solve): the check reads the needed
  person and household columns through the release tool's checkpoint codec
  and weights each household by the release folder's final-weight sidecar
  (``--final-weights-dir``), whose identity must equal the checkpoint's, or
  by the checkpoint's stored pre-solve weights when no folder is given.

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
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_TOOLS_DIR = Path(__file__).resolve().parent

from microcosm.build.us_runtime.h5_io import (  # noqa: E402
    assert_h5_unchanged,
    refuse_denied_pool_h5,
)
from microcosm.build.us_runtime.social_security_erasure_check import (  # noqa: E402
    US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS,
    us_social_security_erasure_check,
)
from microcosm.build.us_runtime.support_provenance import (  # noqa: E402
    support_channel_column,
    support_clone_index_column,
)

_CONSUMER = "check_us_donor_social_security"
_OPTIONAL_PERSON_COLUMNS = (
    support_channel_column("person"),
    support_clone_index_column("person"),
    "age",
)
_FINAL_WEIGHTS_JSON = "final_household_weights.json"
_FINAL_WEIGHTS = "final_household_weights.npy"
_FINAL_WEIGHT_IDS = "final_household_weight_ids.npy"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("source", type=Path, help="release H5 or frame checkpoint")
    parser.add_argument("--out", type=Path, help="write the JSON payload here")
    parser.add_argument(
        "--final-weights-dir",
        type=Path,
        help=(
            "release folder holding the final-weight sidecar for a checkpoint "
            f"({_FINAL_WEIGHTS_JSON}, {_FINAL_WEIGHTS}, {_FINAL_WEIGHT_IDS})"
        ),
    )
    parser.add_argument(
        "--label", help="a name for the source in the payload, such as its release id"
    )
    args = parser.parse_args(argv)

    if _is_frame_checkpoint(args.source):
        person, weights, source = _load_checkpoint(
            args.source, final_weights_dir=args.final_weights_dir
        )
    else:
        if args.final_weights_dir is not None:
            parser.error("--final-weights-dir applies only to a frame checkpoint.")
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


def _is_frame_checkpoint(path: Path) -> bool:
    import h5py

    with h5py.File(path, "r") as h5:
        return "tables" in h5 and "identity_json" in h5.attrs


def _load_release_h5(path: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    sha256 = refuse_denied_pool_h5(path, consumer=_CONSUMER)
    with pd.HDFStore(path, mode="r") as store:
        available = _hdf_columns(store, "person")
        wanted = [
            *US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS,
            *(c for c in _OPTIONAL_PERSON_COLUMNS if c in available),
        ]
        missing = [c for c in US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS if c not in available]
        if missing:
            raise SystemExit(f"{path} has no person column(s) {missing}.")
        person = store.select("person", columns=wanted)
        household = store.select("household", columns=["household_id", "household_weight"])
    assert_h5_unchanged(path, sha256, consumer=_CONSUMER)
    weights = pd.Series(
        household["household_weight"].to_numpy(dtype=np.float64),
        index=household["household_id"].to_numpy(),
    )
    return (
        person,
        weights,
        {"path": str(path), "kind": "release_h5", "sha256": sha256,
         "weights_basis": "the H5's household_weight"},
    )


def _hdf_columns(store: pd.HDFStore, key: str) -> list[str]:
    storer = store.get_storer(key)
    if not storer.is_table:
        raise SystemExit(f"{key!r} is not stored in table format; cannot select columns.")
    return [str(column) for column in storer.attrs.non_index_axes[0][1]]


def _load_checkpoint(
    path: Path, *, final_weights_dir: Path | None
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    import h5py

    if str(_TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(_TOOLS_DIR))
    import build_us_fiscal_refresh_release as release_tool

    with h5py.File(path, "r") as h5:
        identity = json.loads(str(h5.attrs["identity_json"]))
        build_commit = h5.attrs.get("build_commit")
        person = _read_columns(
            release_tool,
            h5["tables"]["person"],
            required=US_SOCIAL_SECURITY_ERASURE_REQUIRED_COLUMNS,
            optional=_OPTIONAL_PERSON_COLUMNS,
        )
        household_ids = _read_columns(
            release_tool, h5["tables"]["household"], required=("household_id",), optional=()
        )["household_id"].to_numpy(dtype=np.int64)
        stored = np.asarray(h5["weights"]["household"]["values"], dtype=np.float64)
    source: dict[str, Any] = {
        "path": str(path),
        "kind": "target_frame_checkpoint",
        "checkpoint_identity": identity,
        "checkpoint_build_commit": None if build_commit is None else str(build_commit),
    }
    if final_weights_dir is None:
        if len(stored) != len(household_ids):
            raise SystemExit("Checkpoint household weights do not align with its households.")
        source["weights_basis"] = "the checkpoint's stored pre-solve household weights"
        return person, pd.Series(stored, index=household_ids), source

    meta = json.loads((final_weights_dir / _FINAL_WEIGHTS_JSON).read_text())
    if meta.get("identity") != identity:
        raise SystemExit(
            "The final-weight sidecar's identity differs from the checkpoint's; "
            "refusing to pair weights from another run."
        )
    ids = np.load(final_weights_dir / _FINAL_WEIGHT_IDS).astype(np.int64)
    values = np.load(final_weights_dir / _FINAL_WEIGHTS).astype(np.float64)
    if len(ids) != len(values):
        raise SystemExit("The final-weight sidecar's ids and weights differ in length.")
    if set(ids.tolist()) != set(household_ids.tolist()):
        raise SystemExit("The final-weight sidecar's households differ from the checkpoint's.")
    source["weights_basis"] = "the release folder's final household weights"
    source["final_weights"] = {
        "dir": str(final_weights_dir),
        "measurement_phase": meta.get("measurement_phase"),
    }
    return person, pd.Series(values, index=ids), source


def _read_columns(
    release_tool: Any,
    group: Any,
    *,
    required: Sequence[str],
    optional: Sequence[str],
) -> pd.DataFrame:
    columns = json.loads(str(group.attrs["columns_json"]))
    slots = {str(column): index for index, column in enumerate(columns)}
    missing = [column for column in required if column not in slots]
    if missing:
        raise SystemExit(f"The checkpoint table has no column(s) {missing}.")
    data: dict[str, Any] = {}
    for column in [*required, *(c for c in optional if c in slots)]:
        column_group = group["columns"][f"{slots[column]:05d}"]
        stored_name = str(column_group.attrs["name"])
        if stored_name != column:
            raise SystemExit(
                f"Checkpoint slot {slots[column]} holds {stored_name!r}, not {column!r}."
            )
        data[column] = release_tool._read_checkpoint_column(column_group)
    return pd.DataFrame(data)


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

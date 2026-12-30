"""Runs inside the throwaway environment of :mod:`microcosm.build.release_simulation`.

``uv`` starts it with ``python -I`` in an environment holding only the build's
model package and policyengine-core (and, for ``load``, this checkout's
``microcosm-data``), so it imports nothing else from Microcosm. It writes its
result as one JSON object to ``--output``, with ``error`` set when it fails
and ``error_kind`` saying whether the Hub could not be reached
(:func:`error_kind`).

``simulate`` reads the year the dataset file stores, writes a sample of the
file's households (:func:`write_sample`) and computes the weighted total of
each output for that year with the country model's ``Microsimulation``,
loading the sample with the model's own dataset class from its file path, as
``microcosm.data.load`` does. ``load`` runs ``microcosm.data.load`` with no
build named and reports which build it returned.

The sample is ``--households`` households chosen at random, with ``--seed``,
from the file's sorted household IDs. It keeps every person of those
households, every row of each other group entity (a benefit unit, a tax
unit, ...) its kept persons belong to, and every other key unchanged, each in
its stored format (table or fixed), with the file's HDF5 root attributes and
any HDF5 node pandas does not read. Every ``*_weight`` column is scaled by
the file's total household weight over the sample's, so the sample's
household weights sum to the file's total. A file with fewer households is
used whole.

A US simulation runs with a recursion limit of at least
:data:`US_RECURSION_LIMIT`, and its result records the limit
(:func:`ensure_us_recursion_limit`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

#: The keys a dataset file stores its year under: the US's, then the UK's.
_YEAR_KEYS = ("_time_period", "time_period")
#: The model package each country's simulation imports.
_MODEL_PACKAGES = {"uk": "policyengine-uk", "us": "policyengine-us"}
#: The lowest recursion limit a US simulation runs with. policyengine-us sets
#: the same floor when it is imported, from the release that has
#: policyengine-us#12446. An earlier one leaves Python's default of 1,000,
#: which net income for 2027 can exceed.
US_RECURSION_LIMIT = 3_000


def _keys(store: Any) -> list[str]:
    return [key.lstrip("/") for key in store.keys()]


def stored_year(source: Path) -> int:
    """The year a dataset file stores, as its model's dataset class reads it."""
    import pandas as pd

    with pd.HDFStore(source, mode="r") as store:
        keys = _keys(store)
        for key in _YEAR_KEYS:
            if key in keys:
                return int(str(store[key].iloc[0])[:4])
    raise ValueError(f"{source} stores no year (no {' or '.join(_YEAR_KEYS)} key)")


def write_sample(
    source: Path, target: Path, *, households: int, seed: int
) -> dict[str, Any]:
    """Write a sample of ``source``'s households to ``target``; say how many
    households each has and the factor its weights were scaled by."""
    import h5py
    import numpy as np
    import pandas as pd

    with pd.HDFStore(source, mode="r") as store:
        keys = _keys(store)
        if "household" not in keys or "person" not in keys:
            raise ValueError(f"{source} has no household or person table")
        formats = {
            key: "table" if store.get_storer(key).is_table else "fixed" for key in keys
        }
        household = store["household"]
        if "household_weight" not in household.columns:
            raise ValueError(f"{source} has no household_weight column")
        household_ids = np.sort(household["household_id"].to_numpy())
        if len(np.unique(household_ids)) != len(household_ids):
            raise ValueError(f"{source} repeats a household ID")
        count = min(households, len(household_ids))
        chosen = np.random.default_rng(seed).choice(
            household_ids, size=count, replace=False
        )
        kept_households = household[household["household_id"].isin(chosen)]
        file_weight = float(household["household_weight"].sum())
        sample_weight = float(kept_households["household_weight"].sum())
        if not (file_weight > 0 and sample_weight > 0):
            raise ValueError(
                f"{source}'s household weights sum to {file_weight}, and the "
                f"sample's to {sample_weight}; both must be positive"
            )
        scale = file_weight / sample_weight
        person = store["person"]
        kept_persons = person[person["person_household_id"].isin(chosen)]
        frames: dict[str, Any] = {"household": kept_households, "person": kept_persons}
        for key in keys:
            if key in frames:
                continue
            frame = store[key]
            link = f"person_{key}_id"
            if (
                isinstance(frame, pd.DataFrame)
                and f"{key}_id" in frame.columns
                and link in kept_persons.columns
            ):
                frame = frame[frame[f"{key}_id"].isin(kept_persons[link])]
            frames[key] = frame
    target.parent.mkdir(parents=True, exist_ok=True)
    with pd.HDFStore(target, mode="w") as sample:
        for key in keys:
            frame = frames[key]
            if isinstance(frame, pd.DataFrame):
                frame = frame.copy()
                for column in frame.columns:
                    if str(column).endswith("_weight"):
                        frame[column] = frame[column] * scale
            sample.put(key, frame, format=formats[key])
    with h5py.File(source, mode="r") as original, h5py.File(target, mode="r+") as copy:
        for name, value in original.attrs.items():
            copy.attrs[name] = value
        for name in original:
            if name not in copy:
                original.copy(original[name], copy, name=name)
    return {
        "households": {"in_file": len(household_ids), "sampled": count},
        "weight_scale": scale,
    }


def ensure_us_recursion_limit() -> dict[str, int]:
    """Raise Python's recursion limit to :data:`US_RECURSION_LIMIT` if it is
    lower, and return the limit the model's import left and the one in use.

    The result shows when a plain install of the model runs with a lower
    limit than this simulation did.
    """
    after_import = sys.getrecursionlimit()
    used = max(after_import, US_RECURSION_LIMIT)
    if used != after_import:
        sys.setrecursionlimit(used)
    return {"after_import": after_import, "used": used}


def _simulate(
    arguments: argparse.Namespace, on_failure: dict[str, Any]
) -> dict[str, Any]:
    """The simulation's result. What it puts in ``on_failure`` is reported
    even if a later step raises."""
    import numpy as np

    country = arguments.country
    if country == "us":
        from policyengine_us import Microsimulation
        from policyengine_us.data import USSingleYearDataset as Dataset
    else:
        from policyengine_uk import Microsimulation
        from policyengine_uk.data import UKSingleYearDataset as Dataset
    source = Path(arguments.dataset)
    year = stored_year(source)
    result: dict[str, Any] = {
        "dataset": str(source),
        "year": year,
        "versions": {
            _MODEL_PACKAGES[country]: version(_MODEL_PACKAGES[country]),
            "policyengine-core": version("policyengine-core"),
        },
    }
    if country == "us":
        result["recursion_limit"] = ensure_us_recursion_limit()
        on_failure["recursion_limit"] = result["recursion_limit"]
    with tempfile.TemporaryDirectory(prefix="microcosm-sample-") as scratch:
        sample = Path(scratch) / "sample.h5"
        result |= write_sample(
            source, sample, households=arguments.households, seed=arguments.seed
        )
        simulation = Microsimulation(dataset=Dataset(file_path=str(sample)))
        outputs: dict[str, Any] = {}
        for variable in arguments.outputs.split(","):
            try:
                values = simulation.calculate(variable, period=year)
                missing = int(np.isnan(np.asarray(values, dtype=float)).sum())
                total = float(values.sum())
            except Exception as error:  # noqa: BLE001 - reported, then refused
                outputs[variable] = {
                    "total": None,
                    "missing": None,
                    "error": f"{type(error).__name__}: {error}",
                }
                continue
            outputs[variable] = {
                "total": total if math.isfinite(total) else None,
                "missing": missing,
                "error": None,
            }
    result["outputs"] = outputs
    return result


def _load(arguments: argparse.Namespace) -> dict[str, Any]:
    from microcosm.data import load
    from microcosm.data.loader import download_certified

    load(arguments.country, arguments.year, variant=arguments.variant)
    # Which build releases.json names as current; it reads releases.json
    # again, so a promotion landing between the two reads would make it name
    # a build the load did not return.
    _path, certified = download_certified(
        arguments.country, arguments.year, variant=arguments.variant
    )
    return {"release": certified.release_id, "build": certified.build}


def _is_transport_error(error: BaseException) -> bool:
    try:
        import httpx
    except ImportError:  # pragma: no cover - huggingface_hub 1.x requires it
        return False
    return isinstance(error, httpx.TransportError)


def error_kind(error: BaseException) -> str:
    """``transport`` when ``error``, or an error that caused it, means the
    Hub could not be reached or could not answer now: a connection failure
    (offline mode included), a timeout, or an HTTP 429 or 5xx answer.
    ``refused`` for anything else, such as the loader refusing the build or
    a file the Hub does not have."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ConnectionError, TimeoutError)) or (
            _is_transport_error(current)
        ):
            return "transport"
        status = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(status, int) and (status == 429 or status >= 500):
            return "transport"
        current = current.__cause__ or current.__context__
    return "refused"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser("simulate")
    simulate.add_argument("--country", choices=sorted(_MODEL_PACKAGES), required=True)
    simulate.add_argument("--dataset", required=True)
    simulate.add_argument("--households", type=int, required=True)
    simulate.add_argument("--seed", type=int, required=True)
    simulate.add_argument("--outputs", required=True)
    simulate.add_argument("--output", required=True)
    load = commands.add_parser("load")
    load.add_argument("--country", required=True)
    load.add_argument("--year", type=int, required=True)
    load.add_argument("--variant", required=True)
    load.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    on_failure: dict[str, Any] = {}
    try:
        if arguments.command == "simulate":
            result = _simulate(arguments, on_failure)
        else:
            result = _load(arguments)
        result["error"] = None
    except Exception as error:  # noqa: BLE001 - reported to the command
        result = {
            **on_failure,
            "error": f"{type(error).__name__}: {error}",
            "error_kind": error_kind(error),
        }
    Path(arguments.output).write_text(json.dumps(result))
    return 0


if __name__ == "__main__":  # pragma: no cover - run by the environment
    sys.exit(main())

"""Propose input-mass values from a gate's drift table, for any country.

The input-mass gate compares a build with the current build of its release
line (microcosm#1095, shared in microcosm#2088). Its tolerance and its drop
limit come from one pair of builds, by the method María ruled for the UK on
10 November 2026 and for the US on 16 December 2026: the exact largest drift
of the judged columns, with no headroom, and their largest drop, rounded up
to the next 0.1. Measure each newly certified pair with this command::

    uv run --no-sync python tools/measure_input_mass_drift.py <build folder>/input_mass_parity.json

The file is any JSON file that holds one drift table: a US build's
``input_mass_parity.json``, or a gate's details. The command reads the one
list under a ``drift_table`` key, or the list ``--pointer`` names (a JSON
pointer, such as ``/export_vs_base_frame/details/drift_table``), and prints
the proposal as JSON (:func:`microcosm.build.input_mass_policy.propose_input_mass_values`):
the two values and the columns that set them, the spread of the drifts, the
judged columns that need a receipt, and whether each receipt in the table
would be stale under the proposed values.

It reads ratios and prints ratios: a drift table holds no totals, and a
column whose country withholds its figures (drift ``null``) sets nothing. It
checks nothing and fails nothing: the values are rulings, and a country
declares them in its ``checks.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from microcosm.build.input_mass_policy import propose_input_mass_values

DRIFT_TABLE_KEY = "drift_table"


def _refuse_constant(name: str) -> float:
    raise ValueError(f"the file holds {name}, which is not a ratio.")


def _read(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path.name}: {exc.strerror}.") from exc
    try:
        return json.loads(text, parse_constant=_refuse_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not JSON: {exc.msg}.") from exc


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def drift_tables(document: Any, pointer: str = "") -> Iterator[tuple[str, list[Any]]]:
    """Every list under a ``drift_table`` key, with its JSON pointer."""

    if isinstance(document, dict):
        for key, value in document.items():
            child = f"{pointer}/{_escape(str(key))}"
            if key == DRIFT_TABLE_KEY and isinstance(value, list):
                yield child, value
            else:
                yield from drift_tables(value, child)
    elif isinstance(document, list):
        for index, value in enumerate(document):
            yield from drift_tables(value, f"{pointer}/{index}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """The value a JSON pointer (RFC 6901) names."""

    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"a JSON pointer starts with '/'; got {pointer!r}.")
    value = document
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and token in value:
            value = value[token]
        elif isinstance(value, list) and token.isdigit() and int(token) < len(value):
            value = value[int(token)]
        else:
            raise ValueError(f"the pointer {pointer!r} names nothing in the file.")
    return value


def measure(path: Path, *, pointer: str | None = None) -> dict[str, Any]:
    """The proposal for the one drift table in ``path``."""

    document = _read(path)
    if pointer is None:
        found = list(drift_tables(document))
        if not found:
            raise ValueError(f"{path.name} holds no {DRIFT_TABLE_KEY!r} list.")
        if len(found) > 1:
            raise ValueError(
                f"{path.name} holds {len(found)} drift tables; name one with "
                f"--pointer: {[where for where, _ in found]}."
            )
        ((pointer, rows),) = found
    else:
        rows = resolve_pointer(document, pointer)
        if not isinstance(rows, list):
            raise ValueError(f"the pointer {pointer!r} names no list.")
    proposal = propose_input_mass_values(rows).record()
    return {"source": {"file": path.name, "pointer": pointer}, **proposal}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Propose input-mass values from a gate's drift table."
    )
    parser.add_argument(
        "evidence", type=Path, help="A JSON file that holds a drift table."
    )
    parser.add_argument(
        "--pointer",
        default=None,
        help="The JSON pointer of the drift table, when the file holds more than one.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        summary = measure(args.evidence.expanduser(), pointer=args.pointer)
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

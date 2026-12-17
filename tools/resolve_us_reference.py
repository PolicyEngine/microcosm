"""Resolve the current build the US export input-mass check compares with.

A US release checks its export's input mass against the current build of the
national line, as the Hub's ``releases.json`` names it (microcosm#2088, the
UK design of microcosm#1095). Route A resolves that build once per run,
before its first stage, and keeps it for the run. This command does the
same for runs outside route A, and checks what a run would compare with
now::

    uv run --no-sync python tools/resolve_us_reference.py --check
    uv run --no-sync python tools/resolve_us_reference.py --output-dir runs/<run>/reference

``--check`` reads the release record and the build's manifest, and
downloads no dataset. ``--output-dir`` downloads the dataset into the Hub
cache, verifies its SHA-256 against the release record, and writes two
files to the directory:

- ``input_mass_reference.json``: the build's input-mass totals and carriers
  over the engine's input variables, which the release and its preflight
  read with ``--export-input-mass-reference-record``. These are aggregates
  of a licensed build: they stay with the run, never in the repository.
- ``reference.json``: the build it names, how it was chosen, and the SHA-256
  of the record. It is written last, so a directory that holds it holds a
  complete reference.

It keeps no copy of the dataset: the record names it by build and SHA-256,
and the Hub keeps every build it lists. It refuses a directory that already
holds a reference, so a run keeps the one it started with. ``--build`` pins
a listed build instead of the current one, recorded as pinned, and refused
if withdrawn. Offline mode (``HF_HUB_OFFLINE``) is refused: a cached
``releases.json`` can name a build that is no longer current.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from microcosm.build.us_runtime.certification_comparison import (
    check_us_current_build,
    resolve_us_current_build,
)
from microcosm.build.us_runtime.input_mass_reference import (
    load_us_input_mass_reference,
    us_input_mass_reference_payload,
)

#: The resolution record, written last.
REFERENCE_RECORD_NAME = "reference.json"
#: The input-mass record the release reads.
INPUT_MASS_REFERENCE_NAME = "input_mass_reference.json"
#: The resolution record's schema.
REFERENCE_RECORD_SCHEMA_VERSION = 1
REFERENCE_RECORD_KIND = "us_export_input_mass_reference_resolution"
#: The data year of the national line's builds.
US_REFERENCE_VINTAGE = "2024"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--build",
        help=(
            "Pin a listed build of the national line instead of its current "
            "one; checked like the current build, refused if withdrawn, and "
            "recorded as pinned."
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--output-dir", type=Path)
    return parser.parse_args(argv)


def _engine_input_variables() -> tuple[str, ...]:
    """The engine's persistable input variables, as the release check totals."""

    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    return tuple(PolicyEngineUSEngine().variables())


def _load_frame(path: Path):
    from microcosm.build.us_runtime.l0_refit_export import load_us_frame

    return load_us_frame(path)


def _write_json(path: Path, payload: Any) -> None:
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(partial, path)


def fetch_reference(
    output_dir: Path,
    *,
    build: str | None = None,
    hub_download: Callable[..., str] | None = None,
    load_frame: Callable[[Path], Any] = _load_frame,
    input_variables: Callable[[], Sequence[str]] = _engine_input_variables,
) -> dict[str, Any]:
    """Resolve the build, write its input-mass record and its resolution record.

    Refuses a directory that already holds a resolution record. A directory
    left with only an input-mass record (a run stopped between the two
    writes) is written again.
    """

    record_path = output_dir / REFERENCE_RECORD_NAME
    if record_path.exists():
        raise ValueError(
            f"{output_dir} already holds a reference ({record_path}); a run "
            "keeps the reference it started with. Resolve into a new directory "
            "to compare with another build."
        )
    dataset, resolved = resolve_us_current_build(build=build, hub_download=hub_download)
    payload = us_input_mass_reference_payload(
        load_frame(Path(dataset)),
        columns=tuple(input_variables()),
        build=resolved.build,
        filename=resolved.filename,
        sha256=resolved.sha256,
        vintage=US_REFERENCE_VINTAGE,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    mass_path = output_dir / INPUT_MASS_REFERENCE_NAME
    _write_json(mass_path, payload)
    # The release reads the record with this loader: refuse here, not there.
    reference = load_us_input_mass_reference(mass_path)
    mass_sha256 = hashlib.sha256(mass_path.read_bytes()).hexdigest()
    _write_json(
        record_path,
        {
            "schema_version": REFERENCE_RECORD_SCHEMA_VERSION,
            "kind": REFERENCE_RECORD_KIND,
            "reference": resolved.record(),
            "input_mass_reference": {
                "file": INPUT_MASS_REFERENCE_NAME,
                "label": reference.label,
                "sha256": mass_sha256,
                "columns": len(reference.totals),
            },
        },
    )
    return {
        "reference": reference.label,
        "selection": resolved.selection,
        "sha256": resolved.sha256,
        "record": str(record_path),
        "input_mass_reference": str(mass_path),
        "input_mass_reference_sha256": mass_sha256,
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    hub_download: Callable[..., str] | None = None,
    load_frame: Callable[[Path], Any] = _load_frame,
    input_variables: Callable[[], Sequence[str]] = _engine_input_variables,
) -> int:
    args = _parse_args(argv)
    try:
        if args.check:
            summary = check_us_current_build(
                build=args.build, hub_download=hub_download
            )
        else:
            summary = fetch_reference(
                args.output_dir.expanduser(),
                build=args.build,
                hub_download=hub_download,
                load_frame=load_frame,
                input_variables=input_variables,
            )
    except (RuntimeError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

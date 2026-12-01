"""Vendor the policyengine-uk parameter values the declared UK uprating appliers read.

The compile of the UK target registry moves SPI amount rows by the ratio of an
engine parameter between 1 January of the fact's opening year and 1 January of
the calibration year (``uk_runtime.hmrc_uprating``). Reading the engine at
compile time would make every compile, and every CI tier that compiles the
fixture subset, depend on the uk extra; instead this tool writes the values the
appliers can ask for, one per declared parameter per 1 January of
``UK_ENGINE_PIN_YEARS``, into ``uk/hmrc_uprating_engine_pins.json`` with the
engine version they came from. A ``requires_uk`` test holds the file in
lockstep with the installed engine, so an engine bump re-runs this tool.

The file also carries the growth policyengine-uk applies to ``household_weight``
when it projects a dataset to a later year (block ``dataset_projection``): the
release write divides the solved weights by it (``uk_runtime.weight_year``,
microcosm#796 A19).

It also writes ``uk/frs_record_aging_engine_pins.json``: each engine parameter
the FRS year ager's declaration names (``uk/frs_record_aging.json``), at 1
January of each pinned FRS vintage's survey year (microcosm#1765). It refuses
to write levels that contradict the declaration: a frozen series that moves,
or another series that is flat between two pinned years.

Usage (with the uk extra installed):

    uv run --no-sync python tools/pin_uk_uprating_engine_values.py [--check]

``--check`` fails instead of writing when a committed file differs from the
installed engine's values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from microcosm.build.uk_runtime.frs_aging import (
    UK_FRS_AGING_PINS_RESOURCE,
    UK_FRS_AGING_RESOURCE,
    uk_frs_aging_parameters,
    uk_frs_aging_pin_instants,
    uk_frs_aging_series_faults,
)
from microcosm.build.uk_runtime.hmrc_uprating import (
    UK_ENGINE_INDEX_BASIS,
    UK_ENGINE_INDEX_PARAMETERS,
    UK_ENGINE_PIN_YEARS,
    UK_ENGINE_PINS_RESOURCE,
    installed_engine_version,
    live_engine_parameter_value,
)
from microcosm.build.uk_runtime.weight_year import (
    UK_WEIGHT_PROJECTION_PARAMETER,
    UK_WEIGHT_PROJECTION_PINS_BLOCK,
    UK_WEIGHT_PROJECTION_VARIABLE,
)

UK_PACKAGE_DIR = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "microcosm-build"
    / "src"
    / "microcosm"
    / "build"
    / "uk"
)


def build_pins() -> dict[str, object]:
    version = installed_engine_version()
    if version == "absent":
        raise SystemExit(
            "policyengine-uk is not installed; sync the uk extra before pinning."
        )
    instants = [f"{year}-01-01" for year in UK_ENGINE_PIN_YEARS]
    values: dict[str, dict[str, float]] = {}
    for path in UK_ENGINE_INDEX_PARAMETERS:
        by_instant: dict[str, float] = {}
        for instant in instants:
            value = live_engine_parameter_value(path, instant)
            if not value > 0:
                raise SystemExit(
                    f"policyengine-uk {version}: {path!r} is {value!r} at {instant}; "
                    "an uprating index must be positive."
                )
            by_instant[instant] = value
        values[path] = by_instant
    growth: dict[str, float] = {}
    for instant in instants:
        value = live_engine_parameter_value(UK_WEIGHT_PROJECTION_PARAMETER, instant)
        if not value > -1:
            raise SystemExit(
                f"policyengine-uk {version}: {UK_WEIGHT_PROJECTION_PARAMETER!r} is "
                f"{value!r} at {instant}; a growth rate must be above -1."
            )
        growth[instant] = value
    return {
        "schema_version": 1,
        "engine": {"package": "policyengine-uk", "version": version},
        "basis": UK_ENGINE_INDEX_BASIS,
        "written_by": "tools/pin_uk_uprating_engine_values.py",
        "instants": instants,
        "values": values,
        UK_WEIGHT_PROJECTION_PINS_BLOCK: {
            UK_WEIGHT_PROJECTION_VARIABLE: {
                "parameter": UK_WEIGHT_PROJECTION_PARAMETER,
                "growth": growth,
            }
        },
    }


def build_aging_pins(version: str) -> dict[str, object]:
    """The FRS year ager's engine levels, one per parameter per survey year."""

    instants = list(uk_frs_aging_pin_instants())
    values: dict[str, dict[str, float]] = {}
    for path in uk_frs_aging_parameters():
        by_instant: dict[str, float] = {}
        for instant in instants:
            value = live_engine_parameter_value(path, instant)
            if not value > 0:
                raise SystemExit(
                    f"policyengine-uk {version}: {path!r} is {value!r} at {instant}; "
                    "an aging series must be positive."
                )
            by_instant[instant] = value
        values[path] = by_instant
    payload: dict[str, object] = {
        "schema_version": 1,
        "engine": {"package": "policyengine-uk", "version": version},
        "basis": (
            "policyengine-uk parameter levels at 1 January of each pinned FRS "
            "vintage's survey year, the dates the FRS year ager reads"
        ),
        "written_by": "tools/pin_uk_uprating_engine_values.py",
        "declaration": UK_FRS_AGING_RESOURCE,
        "instants": instants,
        "values": values,
    }
    faults = uk_frs_aging_series_faults(payload)
    if faults:
        raise SystemExit(
            f"policyengine-uk {version} levels contradict {UK_FRS_AGING_RESOURCE}: "
            + " ".join(faults)
        )
    return payload


def _text(payload: dict[str, object]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail instead of writing when the committed pins differ from the engine",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=UK_PACKAGE_DIR / UK_ENGINE_PINS_RESOURCE,
    )
    parser.add_argument(
        "--aging-output",
        type=Path,
        default=UK_PACKAGE_DIR / UK_FRS_AGING_PINS_RESOURCE,
    )
    args = parser.parse_args(argv)
    payload = build_pins()
    version = str(payload["engine"]["version"])
    written = {args.output: (payload, len(UK_ENGINE_INDEX_PARAMETERS))}
    # The national line's HMRC pins never wait on the pooled line's aging
    # pins: an aging fault is reported on its own, after the HMRC pins are
    # written or checked, and the aging pins are left as they are
    # (microcosm#1765).
    aging_fault: str | None = None
    try:
        written[args.aging_output] = (
            build_aging_pins(version),
            len(uk_frs_aging_parameters()),
        )
    except SystemExit as fault:
        aging_fault = str(fault)
    status = _pin(written, check=args.check, version=version)
    if aging_fault is not None:
        print(
            f"{args.aging_output} left as it is: {aging_fault}",
            file=sys.stderr,
        )
        return 1
    return status


def _pin(
    written: dict[Path, tuple[dict[str, object], int]], *, check: bool, version: str
) -> int:
    """Write each payload, or with ``check`` compare it with the committed
    file; 1 where a committed file is stale."""

    if check:
        stale = [
            output
            for output, (pins, _) in written.items()
            if (output.read_text(encoding="utf-8") if output.is_file() else "")
            != _text(pins)
        ]
        for output in stale:
            print(
                f"{output} differs from policyengine-uk {version}; re-run "
                "without --check.",
                file=sys.stderr,
            )
        if stale:
            return 1
        for output in written:
            print(f"{output} matches policyengine-uk {version}")
        return 0
    for output, (pins, count) in written.items():
        output.write_text(_text(pins), encoding="utf-8")
        print(
            f"wrote {output}: {count} parameters x {len(pins['instants'])} "
            f"instants from policyengine-uk {version}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

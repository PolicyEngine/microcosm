"""Compile the national release's targets with the education option off.

The compile is the release tool's own, up to the calibration surface: period
aging, the packaged district crosswalk, the Federal Student Aid portfolio
(``--scf-education-debt``), the Medicaid enrollment substitutions and
``--target-surface national_state``. It reads no base file and runs no build.

``write`` uses the packages and the release tool of the checkout it is given,
so each checkout compiles its own feed with its own environment::

    <checkout>/.venv/bin/python release_surface.py write <checkout> <feed> <out.json.gz>
    python release_surface.py compare <before.json.gz> <after.json.gz> <report.json>
"""

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def _write(checkout: str, feed: str, out: str) -> None:
    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        fiscal_targets,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.medicaid_take_up import (
        apply_us_medicaid_enrollment_substitutions,
    )
    from microcosm.calibrate import TargetRegistry

    root = Path(checkout).resolve()
    if not Path(fiscal_targets.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"{fiscal_targets.__file__} is not in {root}")
    spec = importlib.util.spec_from_file_location(
        "release_tool", root / "tools" / "build_us_fiscal_refresh_release.py"
    )
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)

    artifact = load_ledger_consumer_artifact(feed)
    registry = fiscal_targets.compile_us_fiscal_target_registry(
        artifact.facts,
        target_period=2024,
        congressional_district_vintage_crosswalk=(
            load_congressional_district_vintage_crosswalk(
                default_congressional_district_vintage_crosswalk_path()
            )
        ),
        age_targets=True,
        student_loan_targets=True,
        attainment_targets=False,
    )
    registry, _substitutions = apply_us_medicaid_enrollment_substitutions(registry)
    kept, receipt = tool._select_target_surface(registry.specs, "national_state")
    record = {
        "feed": Path(feed).name,
        "feed_sha256": artifact.facts_sha256,
        "surface": receipt,
        "surface_version": TargetRegistry(list(kept), country="us").version,
        "targets": [target.to_dict() for target in kept],
    }
    with gzip.open(out, "wt", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True, default=str)
    print(json.dumps({k: v for k, v in record.items() if k != "targets"}))


def _digest(targets: list[dict]) -> str:
    return hashlib.sha256(json.dumps(targets, sort_keys=True).encode()).hexdigest()


def _compare(before: str, after: str, out: str) -> None:
    sides = {}
    for side, path in (("before", before), ("after", after)):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            sides[side] = json.load(stream)
    values = {
        side: {target["name"]: target["value"] for target in record["targets"]}
        for side, record in sides.items()
    }
    if any(len(values[side]) != len(sides[side]["targets"]) for side in sides):
        raise SystemExit("a target name twice")
    shared = values["before"].keys() & values["after"].keys()
    report = {
        side: {
            **{key: value for key, value in record.items() if key != "targets"},
            "targets": len(record["targets"]),
            "targets_sha256": _digest(record["targets"]),
        }
        for side, record in sides.items()
    }
    report["names_only_before"] = sorted(values["before"].keys() - shared)
    report["names_only_after"] = sorted(values["after"].keys() - shared)
    report["changed_values"] = sorted(
        name for name in shared if values["before"][name] != values["after"][name]
    )
    report["same_values"] = len(shared) - len(report["changed_values"])
    report["every_field_and_the_order_equal"] = (
        sides["before"]["targets"] == sides["after"]["targets"]
    )
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"write": _write, "compare": _compare}[sys.argv[1]](*sys.argv[2:5])
